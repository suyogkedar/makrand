import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import pandas as pd
from collections import Counter
import random

def explore_turmeric_dataset(data_dir):
    """Comprehensive exploration of the turmeric dataset"""
    
    print("=" * 60)
    print("TURMERIC DATASET EXPLORATION")
    print("=" * 60)
    
    # Get class directories
    class_dirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    class_dirs.sort()
    
    print(f"\nFound {len(class_dirs)} classes:")
    for i, class_name in enumerate(class_dirs, 1):
        print(f"{i}. {class_name}")
    
    # Dataset statistics
    dataset_stats = {}
    total_images = 0
    
    for class_name in class_dirs:
        class_path = os.path.join(data_dir, class_name)
        image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        count = len(image_files)
        dataset_stats[class_name] = count
        total_images += count
    
    print(f"\nDataset Statistics:")
    print(f"Total Images: {total_images}")
    print(f"Images per class:")
    for class_name, count in dataset_stats.items():
        percentage = (count / total_images) * 100
        print(f"  {class_name}: {count} images ({percentage:.1f}%)")
    
    # Visualize class distribution
    plt.figure(figsize=(12, 8))
    
    # Bar plot
    plt.subplot(2, 2, 1)
    classes = list(dataset_stats.keys())
    counts = list(dataset_stats.values())
    colors = plt.cm.Set3(np.linspace(0, 1, len(classes)))
    
    bars = plt.bar(classes, counts, color=colors)
    plt.title('Images per Class')
    plt.xlabel('Disease Class')
    plt.ylabel('Number of Images')
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                str(count), ha='center', va='bottom')
    
    # Pie chart
    plt.subplot(2, 2, 2)
    plt.pie(counts, labels=classes, autopct='%1.1f%%', colors=colors)
    plt.title('Class Distribution')
    
    # Sample images from each class
    plt.subplot(2, 2, (3, 4))
    plt.axis('off')
    plt.title('Sample Images from Each Class', fontsize=14, pad=20)
    
    # Display sample images in a grid
    fig_samples, axes = plt.subplots(len(classes), 3, figsize=(15, len(classes) * 3))
    if len(classes) == 1:
        axes = axes.reshape(1, -1)
    
    for i, class_name in enumerate(classes):
        class_path = os.path.join(data_dir, class_name)
        image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # Select 3 random images
        sample_images = random.sample(image_files, min(3, len(image_files)))
        
        for j, img_name in enumerate(sample_images):
            img_path = os.path.join(class_path, img_name)
            try:
                img = Image.open(img_path)
                axes[i, j].imshow(img)
                axes[i, j].set_title(f'{class_name}\n{img_name}', fontsize=8)
                axes[i, j].axis('off')
            except Exception as e:
                axes[i, j].text(0.5, 0.5, f'Error loading\n{img_name}', 
                              ha='center', va='center', transform=axes[i, j].transAxes)
                axes[i, j].axis('off')
    
    plt.tight_layout()
    plt.savefig('data_exploration.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Analyze image properties
    print("\n" + "=" * 60)
    print("IMAGE PROPERTIES ANALYSIS")
    print("=" * 60)
    
    image_properties = {
        'widths': [],
        'heights': [],
        'sizes': [],
        'classes': []
    }
    
    # Sample 50 images from each class for analysis
    for class_name in classes:
        class_path = os.path.join(data_dir, class_name)
        image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # Sample up to 50 images
        sample_files = random.sample(image_files, min(50, len(image_files)))
        
        for img_name in sample_files:
            img_path = os.path.join(class_path, img_name)
            try:
                img = Image.open(img_path)
                width, height = img.size
                file_size = os.path.getsize(img_path)
                
                image_properties['widths'].append(width)
                image_properties['heights'].append(height)
                image_properties['sizes'].append(file_size / 1024)  # KB
                image_properties['classes'].append(class_name)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
    
    # Convert to DataFrame for easier analysis
    df = pd.DataFrame(image_properties)
    
    print(f"\nAnalyzed {len(df)} sample images:")
    print("\nImage Dimensions:")
    print(f"Width - Min: {df['widths'].min()}, Max: {df['widths'].max()}, Mean: {df['widths'].mean():.1f}")
    print(f"Height - Min: {df['heights'].min()}, Max: {df['heights'].max()}, Mean: {df['heights'].mean():.1f}")
    print(f"\nFile Sizes (KB):")
    print(f"Min: {df['sizes'].min():.1f}, Max: {df['sizes'].max():.1f}, Mean: {df['sizes'].mean():.1f}")
    
    # Visualize image properties
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Width distribution
    axes[0, 0].hist(df['widths'], bins=30, alpha=0.7, color='blue')
    axes[0, 0].set_title('Image Width Distribution')
    axes[0, 0].set_xlabel('Width (pixels)')
    axes[0, 0].set_ylabel('Frequency')
    
    # Height distribution
    axes[0, 1].hist(df['heights'], bins=30, alpha=0.7, color='green')
    axes[0, 1].set_title('Image Height Distribution')
    axes[0, 1].set_xlabel('Height (pixels)')
    axes[0, 1].set_ylabel('Frequency')
    
    # File size distribution
    axes[0, 2].hist(df['sizes'], bins=30, alpha=0.7, color='red')
    axes[0, 2].set_title('File Size Distribution')
    axes[0, 2].set_xlabel('Size (KB)')
    axes[0, 2].set_ylabel('Frequency')
    
    # Scatter plot: width vs height
    colors_map = {cls: plt.cm.Set3(i) for i, cls in enumerate(classes)}
    for cls in classes:
        cls_data = df[df['classes'] == cls]
        axes[1, 0].scatter(cls_data['widths'], cls_data['heights'], 
                          c=[colors_map[cls]], label=cls, alpha=0.6)
    axes[1, 0].set_title('Width vs Height by Class')
    axes[1, 0].set_xlabel('Width (pixels)')
    axes[1, 0].set_ylabel('Height (pixels)')
    axes[1, 0].legend()
    
    # Box plot: file sizes by class
    df.boxplot(column='sizes', by='classes', ax=axes[1, 1])
    axes[1, 1].set_title('File Size by Class')
    axes[1, 1].set_xlabel('Class')
    axes[1, 1].set_ylabel('Size (KB)')
    plt.suptitle('')  # Remove default title
    
    # Aspect ratio analysis
    df['aspect_ratio'] = df['widths'] / df['heights']
    axes[1, 2].hist(df['aspect_ratio'], bins=30, alpha=0.7, color='purple')
    axes[1, 2].set_title('Aspect Ratio Distribution')
    axes[1, 2].set_xlabel('Aspect Ratio (Width/Height)')
    axes[1, 2].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('image_properties_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create summary report
    print("\n" + "=" * 60)
    print("DATASET SUMMARY REPORT")
    print("=" * 60)
    
    summary_report = {
        'dataset_path': data_dir,
        'total_classes': len(classes),
        'class_names': classes,
        'total_images': total_images,
        'images_per_class': dataset_stats,
        'is_balanced': len(set(dataset_stats.values())) == 1,
        'image_properties': {
            'avg_width': float(df['widths'].mean()),
            'avg_height': float(df['heights'].mean()),
            'avg_size_kb': float(df['sizes'].mean()),
            'avg_aspect_ratio': float(df['aspect_ratio'].mean())
        }
    }
    
    print(f"✅ Dataset is {'balanced' if summary_report['is_balanced'] else 'imbalanced'}")
    print(f"✅ Ready for machine learning with {total_images} total images")
    print(f"✅ Recommended input size: 224x224 (standard for transfer learning)")
    print(f"✅ Average file size: {summary_report['image_properties']['avg_size_kb']:.1f} KB")
    
    return summary_report

def main():
    # Dataset path
    data_dir = r'E:\turmeric_dataset'
    
    if not os.path.exists(data_dir):
        print(f"Error: Dataset directory not found at {data_dir}")
        print("Please ensure the turmeric dataset is available at the specified path.")
        return
    
    # Explore dataset
    summary = explore_turmeric_dataset(data_dir)
    
    # Save summary report
    import json
    with open('dataset_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n📊 Dataset exploration completed!")
    print(f"📁 Summary saved to: dataset_summary.json")
    print(f"🖼️  Visualizations saved to: data_exploration.png, image_properties_analysis.png")

if __name__ == "__main__":
    main()
