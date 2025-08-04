
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import json
import os
import numpy as np
import wandb
from tqdm import tqdm
import matplotlib.pyplot as plt
import cv2

class FillAwareLoss(nn.Module):
    """Fill-aware loss that works with your existing model"""
    
    def __init__(self, mse_weight=1.0, fill_weight=3.0):
        super().__init__()
        self.mse_weight = mse_weight
        self.fill_weight = fill_weight
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
    
    def forward(self, pred, target, polygon_mask=None):
        # Basic reconstruction loss
        mse_loss = self.mse_loss(pred, target)
        l1_loss = self.l1_loss(pred, target)
        
        total_loss = self.mse_weight * mse_loss + 0.2 * l1_loss
        
        # Fill-specific loss if we have polygon mask
        if polygon_mask is not None:
            # Focus on polygon regions - heavily penalize wrong filling
            polygon_pred = pred * polygon_mask
            polygon_target = target * polygon_mask
            
            fill_loss = self.mse_loss(polygon_pred, polygon_target)
            total_loss += self.fill_weight * fill_loss
            
            # Color consistency within polygon regions
            consistency_loss = self._color_consistency_loss(polygon_pred, polygon_target)
            total_loss += 0.5 * consistency_loss
        
        return total_loss
    
    def _color_consistency_loss(self, pred, target):
        """Encourage uniform color within filled regions"""
        batch_size = pred.size(0)
        consistency_loss = 0
        
        for b in range(batch_size):
            # Calculate color variance for each channel
            pred_vars = torch.var(pred[b].view(3, -1), dim=1)
            target_vars = torch.var(target[b].view(3, -1), dim=1)
            
            # We want similar variance patterns
            consistency_loss += torch.mean(torch.abs(pred_vars - target_vars))
        
        return consistency_loss / batch_size

class ImprovedPolygonDataset(Dataset):
    """Dataset with polygon mask extraction"""
    
    def __init__(self, data_dir, data_json, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        
        with open(data_json, 'r') as f:
            self.data = json.load(f)
        
        self.samples = []
        for entry in self.data:
            try:
                input_path = os.path.join(data_dir, 'inputs', entry['input_polygon'])
                output_path = os.path.join(data_dir, 'outputs', entry['output_image'])
                
                if os.path.exists(input_path) and os.path.exists(output_path):
                    self.samples.append({
                        'input_path': input_path,
                        'output_path': output_path,
                        'color': entry['colour']
                    })
            except Exception as e:
                continue
        
        print(f"Loaded {len(self.samples)} samples")

    def _extract_polygon_mask(self, input_img):
        """Extract polygon region from input image"""
        input_np = np.array(input_img)
        
        # Create mask from non-white pixels (assuming white background)
        mask = (input_np < 250).astype(np.uint8)
        
        # Find and fill contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled_mask = np.zeros_like(mask, dtype=np.float32)
        
        if len(contours) > 0:
            largest_contour = max(contours, key=cv2.contourArea)
            cv2.fillPoly(filled_mask, [largest_contour], 1.0)
        
        return filled_mask

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        try:
            input_img = Image.open(sample['input_path']).convert('L')
            output_img = Image.open(sample['output_path']).convert('RGB')
            
            # Extract polygon mask
            polygon_mask = self._extract_polygon_mask(input_img)
            
            # Get color index
            from conditional_unet import get_color_index
            color_idx = get_color_index(sample['color'])
            
            # Apply transforms
            if self.transform:
                seed = np.random.randint(2147483647)
                
                torch.manual_seed(seed)
                input_img = self.transform(input_img)
                
                torch.manual_seed(seed)
                output_img = self.transform(output_img)
                
                # Transform mask
                mask_pil = Image.fromarray((polygon_mask * 255).astype(np.uint8))
                polygon_mask = self.transform(mask_pil)
            
            return {
                'input': input_img,
                'output': output_img,
                'polygon_mask': polygon_mask,
                'color_idx': torch.tensor(color_idx, dtype=torch.long),
                'color_name': sample['color']
            }
            
        except Exception as e:
            print(f"Error loading sample {idx}: {e}")
            dummy_img = torch.zeros(1, 256, 256)
            dummy_color = torch.zeros(3, 256, 256)
            dummy_mask = torch.zeros(1, 256, 256)
            
            return {
                'input': dummy_img,
                'output': dummy_color,
                'polygon_mask': dummy_mask,
                'color_idx': torch.tensor(0, dtype=torch.long),
                'color_name': 'red'
            }

class ImprovedTrainer:
    """Trainer with fill-aware loss"""
    
    def __init__(self, model, train_loader, val_loader, device, config):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        
        # Use improved loss function
        self.criterion = FillAwareLoss(mse_weight=1.0, fill_weight=3.0)
        
        # Better optimizer settings
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config['num_epochs'],
            eta_min=config['learning_rate'] * 0.01
        )
        
        self.best_val_loss = float('inf')

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        num_batches = len(self.train_loader)
        
        pbar = tqdm(self.train_loader, desc='Training')
        for batch in pbar:
            inputs = batch['input'].to(self.device)
            targets = batch['output'].to(self.device)
            masks = batch['polygon_mask'].to(self.device)
            color_indices = batch['color_idx'].to(self.device)
            
            self.optimizer.zero_grad()
            
            # Your existing model forward pass
            outputs = self.model(inputs, color_indices)
            
            # Use improved loss with polygon mask
            loss = self.criterion(outputs, targets, masks)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        return total_loss / num_batches

    def validate(self):
        self.model.eval()
        total_loss = 0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                inputs = batch['input'].to(self.device)
                targets = batch['output'].to(self.device)
                masks = batch['polygon_mask'].to(self.device)
                color_indices = batch['color_idx'].to(self.device)
                
                outputs = self.model(inputs, color_indices)
                loss = self.criterion(outputs, targets, masks)
                total_loss += loss.item()
        
        return total_loss / num_batches

    def log_samples(self, epoch, num_samples=4):
        self.model.eval()
        with torch.no_grad():
            batch = next(iter(self.val_loader))
            inputs = batch['input'][:num_samples].to(self.device)
            targets = batch['output'][:num_samples].to(self.device)
            masks = batch['polygon_mask'][:num_samples].to(self.device)
            color_indices = batch['color_idx'][:num_samples].to(self.device)
            color_names = batch['color_name'][:num_samples]
            
            outputs = self.model(inputs, color_indices)
            
            fig, axes = plt.subplots(5, num_samples, figsize=(num_samples*3, 15))
            
            for i in range(num_samples):
                # Input
                axes[0, i].imshow(inputs[i].cpu().squeeze(), cmap='gray')
                axes[0, i].set_title(f'Input\nColor: {color_names[i]}')
                axes[0, i].axis('off')
                
                # Polygon mask
                axes[1, i].imshow(masks[i].cpu().squeeze(), cmap='Blues')
                axes[1, i].set_title('Polygon Mask')
                axes[1, i].axis('off')
                
                # Target
                target_img = targets[i].cpu().permute(1, 2, 0).clamp(0, 1)
                axes[2, i].imshow(target_img)
                axes[2, i].set_title('Target')
                axes[2, i].axis('off')
                
                # Prediction
                output_img = outputs[i].cpu().permute(1, 2, 0).clamp(0, 1)
                axes[3, i].imshow(output_img)
                axes[3, i].set_title('Prediction')
                axes[3, i].axis('off')
                
                # Difference
                diff_img = torch.abs(targets[i] - outputs[i]).cpu().permute(1, 2, 0).clamp(0, 1)
                axes[4, i].imshow(diff_img)
                axes[4, i].set_title('Difference')
                axes[4, i].axis('off')
            
            plt.tight_layout()
            wandb.log({"predictions": wandb.Image(fig), "epoch": epoch})
            plt.close()

    def save_checkpoint(self, epoch, filepath):
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }, filepath)

    def train(self, num_epochs):
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            train_loss = self.train_epoch()
            val_loss = self.validate()
            
            self.scheduler.step()
            
            wandb.log({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": self.optimizer.param_groups[0]['lr']
            })
            
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch + 1, 'best_model.pth')
                print(f"New best model saved with val_loss: {val_loss:.4f}")
            
            if (epoch + 1) % 5 == 0:
                self.log_samples(epoch + 1)

def main():
    # Use your existing model
    from conditional_unet import create_model, COLOR_MAP
    
    config = {
        'batch_size': 8,
        'learning_rate': 1e-4,  # Lower learning rate
        'weight_decay': 1e-4,
        'num_epochs': 200,
        'image_size': 256,
        'num_workers': 2
    }
    
    wandb.init(
        project="polygon-coloring-improved",
        config=config,
        name="fill-aware-loss-fix"
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Simple transforms
    transform = transforms.Compose([
        transforms.Resize((config['image_size'], config['image_size'])),
        transforms.ToTensor()
    ])
    
    # Use improved dataset
    train_dataset = ImprovedPolygonDataset(
        data_dir='/content/drive/MyDrive/dataset/training',
        data_json='/content/drive/MyDrive/dataset/training/data.json',
        transform=transform
    )
    
    val_dataset = ImprovedPolygonDataset(
        data_dir='/content/drive/MyDrive/dataset/validation',
        data_json='/content/drive/MyDrive/dataset/validation/data.json',
        transform=transform
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=config['batch_size'], shuffle=True,
        num_workers=config['num_workers'], pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=config['batch_size'], shuffle=False,
        num_workers=config['num_workers'], pin_memory=True
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Use your existing model
    model = create_model(num_colors=len(COLOR_MAP))
    
    # Use improved trainer
    trainer = ImprovedTrainer(model, train_loader, val_loader, device, config)
    trainer.train(config['num_epochs'])
    
    wandb.finish()
    print("Training completed!")

if __name__ == "__main__":
    main()