import json
import os

def check_json_structure(json_path):
    """Check the structure of the JSON file to understand the data format"""
    if not os.path.exists(json_path):
        print(f"File not found: {json_path}")
        return
    
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        print(f"JSON file: {json_path}")
        print(f"Type: {type(data)}")
        print(f"Length: {len(data) if hasattr(data, '__len__') else 'N/A'}")
        
        if isinstance(data, list) and len(data) > 0:
            print("\nFirst few entries:")
            for i, entry in enumerate(data[:3]):
                print(f"Entry {i}: {entry}")
                if isinstance(entry, dict):
                    print(f"  Keys: {list(entry.keys())}")
        elif isinstance(data, dict):
            print(f"Dictionary keys: {list(data.keys())}")
            # Show first few key-value pairs
            for i, (key, value) in enumerate(list(data.items())[:3]):
                print(f"{key}: {value}")
        
    except Exception as e:
        print(f"Error reading JSON: {e}")

# Check both training and validation JSON files
print("Checking training data structure:")
check_json_structure('dataset/training/data.json')

print("\n" + "="*50 + "\n")

print("Checking validation data structure:")
check_json_structure('dataset/validation/data.json')

# Also check if the directory structure exists
def check_directory_structure():
    """Check if the expected directories exist"""
    paths_to_check = [
        'dataset/training/inputs',
        'dataset/training/outputs', 
        'dataset/training/data.json',
        'dataset/validation/inputs',
        'dataset/validation/outputs',
        'dataset/validation/data.json'
    ]
    
    print("\nDirectory structure check:")
    for path in paths_to_check:
        exists = os.path.exists(path)
        print(f"{'✓' if exists else '✗'} {path}")
        
        if exists and os.path.isdir(path):
            files = os.listdir(path)
            print(f"    Contains {len(files)} files")
            if len(files) > 0:
                print(f"    Sample files: {files[:3]}")

check_directory_structure()