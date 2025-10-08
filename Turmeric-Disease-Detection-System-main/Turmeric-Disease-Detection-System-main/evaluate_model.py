#!/usr/bin/env python3
"""
🔬 Turmeric Disease Detection - Model Evaluation Script
======================================================

This script evaluates the trained model on test images and provides
detailed performance metrics, confusion matrix, and error analysis.

Usage:
    python evaluate_model.py [--dataset_path path] [--output_dir results]
"""

import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import tensorflow as tf
from predict import TurmericDiseasePredictor


class ModelEvaluator:
    """Comprehensive model evaluation utility."""
    
    def __init__(self, dataset_path="E:/turmeric_dataset", output_dir="results"):
        self.dataset_path = Path(dataset_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize predictor
        self.predictor = TurmericDiseasePredictor()
        self.class_names = self.predictor.class_names
        
        # Results storage
        self.results = []
        self.y_true = []
        self.y_pred = []
        self.y_prob = []
        
    def load_test_images(self, test_split=0.2):
        """Load test images from the dataset."""
        print("📁 Loading test images...")
        
        test_images = []
        
        for class_name in self.class_names:
            class_dir = self.dataset_path / class_name
            if not class_dir.exists():
                print(f"⚠️  Warning: Class directory not found: {class_dir}")
                continue
                
            # Get all images in the class
            images = (
                list(class_dir.glob("*.jpg")) + 
                list(class_dir.glob("*.jpeg")) + 
                list(class_dir.glob("*.png"))
            )
            
            # Take last 20% as test set (simple split)
            n_test = max(1, int(len(images) * test_split))
            test_imgs = images[-n_test:]
            
            for img_path in test_imgs:
                test_images.append({
                    'path': img_path,
                    'true_class': class_name,
                    'class_idx': self.class_names.index(class_name)
                })
        
        print(f"✅ Loaded {len(test_images)} test images")
        return test_images
    
    def evaluate_batch(self, test_images):
        """Evaluate model on batch of test images."""
        print("🔬 Running batch evaluation...")
        
        for i, img_info in enumerate(test_images):
            img_path = str(img_info['path'])
            true_class = img_info['true_class']
            
            try:
                # Make prediction
                result = self.predictor.predict_single(img_path)
                
                # Store results
                self.results.append({
                    'image_path': img_path,
                    'image_name': img_info['path'].name,
                    'true_class': true_class,
                    'predicted_class': result['predicted_class'],
                    'confidence': result['confidence'],
                    'correct': result['predicted_class'] == true_class,
                    'probabilities': result['all_probabilities']
                })
                
                # Store for metrics calculation
                self.y_true.append(true_class)
                self.y_pred.append(result['predicted_class'])
                self.y_prob.append(result['all_probabilities'])
                
                if (i + 1) % 10 == 0:
                    print(f"   Processed {i + 1}/{len(test_images)} images...")
                    
            except Exception as e:
                print(f"❌ Error processing {img_path}: {e}")
                continue
        
        print(f"✅ Evaluation complete! Processed {len(self.results)} images")
    
    def calculate_metrics(self):
        """Calculate comprehensive evaluation metrics."""
        print("📊 Calculating performance metrics...")
        
        # Basic metrics
        accuracy = accuracy_score(self.y_true, self.y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            self.y_true, self.y_pred, average=None, labels=self.class_names
        )
        
        # Per-class metrics
        class_metrics = {}
        for i, class_name in enumerate(self.class_names):
            class_metrics[class_name] = {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1_score': float(f1[i]),
                'support': int(support[i])
            }
        
        # Overall metrics
        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
            self.y_true, self.y_pred, average='macro'
        )
        weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
            self.y_true, self.y_pred, average='weighted'
        )
        
        metrics = {
            'accuracy': float(accuracy),
            'macro_avg': {
                'precision': float(macro_precision),
                'recall': float(macro_recall),
                'f1_score': float(macro_f1)
            },
            'weighted_avg': {
                'precision': float(weighted_precision),
                'recall': float(weighted_recall),
                'f1_score': float(weighted_f1)
            },
            'per_class': class_metrics
        }
        
        return metrics
    
    def plot_confusion_matrix(self, save_path=None):
        """Create and save confusion matrix plot."""
        cm = confusion_matrix(self.y_true, self.y_pred, labels=self.class_names)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names
        )
        plt.title('Confusion Matrix - Model Evaluation', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Class', fontsize=12)
        plt.ylabel('True Class', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Confusion matrix saved: {save_path}")
        
        plt.show()
    
    def plot_class_performance(self, metrics, save_path=None):
        """Plot per-class performance metrics."""
        classes = list(metrics['per_class'].keys())
        precisions = [metrics['per_class'][c]['precision'] for c in classes]
        recalls = [metrics['per_class'][c]['recall'] for c in classes]
        f1_scores = [metrics['per_class'][c]['f1_score'] for c in classes]
        
        x = np.arange(len(classes))
        width = 0.25
        
        plt.figure(figsize=(12, 6))
        
        plt.bar(x - width, precisions, width, label='Precision', alpha=0.8)
        plt.bar(x, recalls, width, label='Recall', alpha=0.8)
        plt.bar(x + width, f1_scores, width, label='F1-Score', alpha=0.8)
        
        plt.xlabel('Disease Classes', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.title('Per-Class Performance Metrics', fontsize=16, fontweight='bold')
        plt.xticks(x, classes, rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Class performance plot saved: {save_path}")
        
        plt.show()
    
    def analyze_errors(self):
        """Analyze prediction errors in detail."""
        errors = [r for r in self.results if not r['correct']]
        
        if not errors:
            print("🎉 Perfect accuracy! No errors to analyze.")
            return
        
        print(f"\n🔍 ERROR ANALYSIS ({len(errors)} errors out of {len(self.results)} predictions):")
        print("-" * 70)
        
        # Group errors by true class
        error_by_class = {}
        for error in errors:
            true_class = error['true_class']
            if true_class not in error_by_class:
                error_by_class[true_class] = []
            error_by_class[true_class].append(error)
        
        for true_class, class_errors in error_by_class.items():
            print(f"\n📋 {true_class} ({len(class_errors)} errors):")
            
            # Count prediction distribution
            pred_counts = {}
            for error in class_errors:
                pred = error['predicted_class']
                pred_counts[pred] = pred_counts.get(pred, 0) + 1
            
            for pred_class, count in pred_counts.items():
                confidence_avg = np.mean([e['confidence'] for e in class_errors 
                                        if e['predicted_class'] == pred_class])
                print(f"   → {pred_class}: {count} times (avg confidence: {confidence_avg:.2%})")
    
    def save_detailed_results(self, metrics, save_path=None):
        """Save detailed evaluation results to JSON."""
        if save_path is None:
            save_path = self.output_dir / "evaluation_results.json"
        
        evaluation_data = {
            'evaluation_summary': {
                'total_images': len(self.results),
                'correct_predictions': sum(1 for r in self.results if r['correct']),
                'accuracy': metrics['accuracy'],
                'timestamp': pd.Timestamp.now().isoformat()
            },
            'metrics': metrics,
            'detailed_results': self.results
        }
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(evaluation_data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Detailed results saved: {save_path}")
    
    def print_summary(self, metrics):
        """Print evaluation summary."""
        print("\n" + "="*60)
        print("📊 EVALUATION SUMMARY")
        print("="*60)
        print(f"Total Images Tested: {len(self.results)}")
        print(f"Overall Accuracy: {metrics['accuracy']:.3f} ({metrics['accuracy']:.1%})")
        print(f"Macro F1-Score: {metrics['macro_avg']['f1_score']:.3f}")
        print(f"Weighted F1-Score: {metrics['weighted_avg']['f1_score']:.3f}")
        print("\n📋 Per-Class Performance:")
        print("-" * 60)
        
        for class_name in self.class_names:
            class_metrics = metrics['per_class'][class_name]
            print(f"{class_name:15} | "
                  f"Precision: {class_metrics['precision']:.3f} | "
                  f"Recall: {class_metrics['recall']:.3f} | "
                  f"F1: {class_metrics['f1_score']:.3f} | "
                  f"Support: {class_metrics['support']}")
        
        print("="*60)


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate turmeric disease detection model')
    parser.add_argument('--dataset_path', default='E:/turmeric_dataset', 
                       help='Path to the turmeric dataset')
    parser.add_argument('--output_dir', default='results', 
                       help='Output directory for results')
    parser.add_argument('--test_split', type=float, default=0.2, 
                       help='Fraction of data to use for testing')
    
    args = parser.parse_args()
    
    print("🌿 Turmeric Disease Detection - Model Evaluation")
    print("="*50)
    
    try:
        # Initialize evaluator
        evaluator = ModelEvaluator(args.dataset_path, args.output_dir)
        
        # Load test images
        test_images = evaluator.load_test_images(args.test_split)
        
        if not test_images:
            print("❌ No test images found!")
            return 1
        
        # Run evaluation
        evaluator.evaluate_batch(test_images)
        
        # Calculate metrics
        metrics = evaluator.calculate_metrics()
        
        # Print summary
        evaluator.print_summary(metrics)
        
        # Error analysis
        evaluator.analyze_errors()
        
        # Generate plots
        evaluator.plot_confusion_matrix(
            evaluator.output_dir / "evaluation_confusion_matrix.png"
        )
        evaluator.plot_class_performance(
            metrics, 
            evaluator.output_dir / "evaluation_class_performance.png"
        )
        
        # Save results
        evaluator.save_detailed_results(metrics)
        
        print("\n🎉 Evaluation completed successfully!")
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
