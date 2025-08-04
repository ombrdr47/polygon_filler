import json
from collections import Counter

def check_colors_in_dataset():
    """Check what colors are present in both training and validation datasets"""
    
    all_colors = []
    
    # Check training data
    try:
        with open('dataset/training/data.json', 'r') as f:
            train_data = json.load(f)
        
        train_colors = [entry['colour'] for entry in train_data]
        all_colors.extend(train_colors)
        print(f"Training dataset has {len(train_colors)} samples")
        
    except Exception as e:
        print(f"Error reading training data: {e}")
    
    # Check validation data
    try:
        with open('dataset/validation/data.json', 'r') as f:
            val_data = json.load(f)
        
        val_colors = [entry['colour'] for entry in val_data]
        all_colors.extend(val_colors)
        print(f"Validation dataset has {len(val_colors)} samples")
        
    except Exception as e:
        print(f"Error reading validation data: {e}")
    
    # Count unique colors
    color_counts = Counter(all_colors)
    unique_colors = sorted(color_counts.keys())
    
    print(f"\nTotal samples: {len(all_colors)}")
    print(f"Unique colors found: {len(unique_colors)}")
    print("\nColor distribution:")
    for color in unique_colors:
        print(f"  {color}: {color_counts[color]} samples")
    
    # Define the expanded COLOR_MAP here to avoid import issues
    COLOR_MAP = {
        'red': 0,
        'blue': 1,
        'green': 2,
        'yellow': 3,
        'purple': 4,
        'orange': 5,
        'pink': 6,
        'brown': 7,
        'black': 8,
        'white': 9,
        'cyan': 10,
        'magenta': 11,
        'gray': 12,
        'grey': 12,  # Same as gray
        'lime': 13,
        'navy': 14,
        'maroon': 15,
        'olive': 16,
        'teal': 17,
        'silver': 18,
        'gold': 19
    }
    
    def get_color_index(color_name):
        """Convert color name to index"""
        color_lower = color_name.lower()
        if color_lower in COLOR_MAP:
            return COLOR_MAP[color_lower]
        else:
            print(f"Warning: Unknown color '{color_name}', using red (index 0)")
            return 0  # Default to red
    
    print(f"\nColor mapping check:")
    missing_colors = []
    for color in unique_colors:
        idx = get_color_index(color)
        if color.lower() not in COLOR_MAP:
            missing_colors.append(color)
            print(f"  {color} -> {idx} (WARNING: not in COLOR_MAP, defaulting to red)")
        else:
            print(f"  {color} -> {idx}")
    
    if missing_colors:
        print(f"\nMissing colors that need to be added to COLOR_MAP: {missing_colors}")
    else:
        print(f"\nAll colors are supported!")
    
    return unique_colors, color_counts

if __name__ == "__main__":
    check_colors_in_dataset()