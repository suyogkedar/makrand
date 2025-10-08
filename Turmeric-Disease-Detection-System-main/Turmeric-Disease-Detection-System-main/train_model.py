import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import os
import json
from datetime import datetime

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

class TurmericDiseaseDetector:
    def __init__(self, data_dir, img_size=(224, 224), batch_size=32):
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = None
        self.history = None
        self.class_names = None
        
    def prepare_data(self):
        """Prepare training and validation datasets"""
        print("Preparing datasets...")
        
        # Create training dataset
        self.train_ds = tf.keras.utils.image_dataset_from_directory(
            self.data_dir,
            validation_split=0.2,
            subset="training",
            seed=42,
            image_size=self.img_size,
            batch_size=self.batch_size
        )
        
        # Create validation dataset
        self.val_ds = tf.keras.utils.image_dataset_from_directory(
            self.data_dir,
            validation_split=0.2,
            subset="validation",
            seed=42,
            image_size=self.img_size,
            batch_size=self.batch_size
        )
        
        self.class_names = self.train_ds.class_names
        print(f"Found classes: {self.class_names}")
        
        # Configure datasets for performance
        AUTOTUNE = tf.data.AUTOTUNE
        self.train_ds = self.train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
        self.val_ds = self.val_ds.cache().prefetch(buffer_size=AUTOTUNE)
        
        return self.train_ds, self.val_ds
    
    def create_data_augmentation(self):
        """Create data augmentation layer"""
        return keras.Sequential([
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.2),
            layers.RandomZoom(0.2),
            layers.RandomBrightness(0.2),
            layers.RandomContrast(0.2),
        ])
    
    def build_model(self):
        """Build the CNN model"""
        print("Building model...")
        
        # Data augmentation
        data_augmentation = self.create_data_augmentation()
        
        # Preprocessing
        preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input
        
        # Create the base model from the pre-trained MobileNetV2
        IMG_SHAPE = self.img_size + (3,)
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=IMG_SHAPE,
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze the base model
        base_model.trainable = False
        
        # Add custom classification head
        inputs = tf.keras.Input(shape=IMG_SHAPE)
        x = data_augmentation(inputs)
        x = preprocess_input(x)
        x = base_model(x, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        outputs = tf.keras.layers.Dense(len(self.class_names), activation='softmax')(x)
        
        self.model = tf.keras.Model(inputs, outputs)
        
        # Compile the model
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=['accuracy']
        )
        
        print("Model built successfully!")
        return self.model
    
    def train_model(self, epochs=20):
        """Train the model"""
        print(f"Starting training for {epochs} epochs...")
        
        # Callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=5,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=3,
                min_lr=0.0001
            ),
            tf.keras.callbacks.ModelCheckpoint(
                'models/best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max'
            )
        ]
        
        # Create models directory
        os.makedirs('models', exist_ok=True)
        
        # Train the model
        self.history = self.model.fit(
            self.train_ds,
            epochs=epochs,
            validation_data=self.val_ds,
            callbacks=callbacks,
            verbose=1
        )
        
        print("Training completed!")
        return self.history
    
    def fine_tune_model(self, epochs=10):
        """Fine-tune the model by unfreezing some layers"""
        print("Starting fine-tuning...")
        
        # Find the MobileNetV2 base model layer
        base_model = None
        for layer in self.model.layers:
            if hasattr(layer, 'layers') and 'mobilenet' in layer.name.lower():
                base_model = layer
                break
        
        if base_model is None:
            print("Could not find MobileNetV2 base model. Skipping fine-tuning.")
            return
            
        base_model.trainable = True
        
        # Fine-tune from this layer onwards
        fine_tune_at = 100
        
        # Freeze all the layers before fine_tune_at
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
        
        # Recompile with a lower learning rate
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001/10),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=['accuracy']
        )
        
        # Continue training
        fine_tune_epochs = epochs
        total_epochs = len(self.history.history['loss']) + fine_tune_epochs
        
        history_fine = self.model.fit(
            self.train_ds,
            epochs=total_epochs,
            initial_epoch=len(self.history.history['loss']),
            validation_data=self.val_ds,
            callbacks=[
                tf.keras.callbacks.ModelCheckpoint(
                    'models/fine_tuned_model.h5',
                    monitor='val_accuracy',
                    save_best_only=True,
                    mode='max'
                )
            ],
            verbose=1
        )
        
        # Combine histories
        for key in self.history.history.keys():
            self.history.history[key].extend(history_fine.history[key])
        
        print("Fine-tuning completed!")
    
    def evaluate_model(self):
        """Evaluate the model and create visualizations"""
        print("Evaluating model...")
        
        # Get predictions
        y_true = []
        y_pred = []
        
        for images, labels in self.val_ds:
            predictions = self.model.predict(images, verbose=0)
            y_true.extend(labels.numpy())
            y_pred.extend(np.argmax(predictions, axis=1))
        
        # Classification report
        report = classification_report(
            y_true, y_pred, 
            target_names=self.class_names, 
            output_dict=True
        )
        
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=self.class_names))
        
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, 
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return report
    
    def plot_training_history(self):
        """Plot training history"""
        os.makedirs('results', exist_ok=True)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot training & validation accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot training & validation loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('results/training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model_info(self, report):
        """Save model information and metrics"""
        model_info = {
            'timestamp': datetime.now().isoformat(),
            'model_architecture': 'MobileNetV2 + Custom Head',
            'image_size': self.img_size,
            'batch_size': self.batch_size,
            'class_names': self.class_names,
            'classification_report': report,
            'total_epochs': len(self.history.history['loss'])
        }
        
        with open('models/model_info.json', 'w') as f:
            json.dump(model_info, f, indent=2)
        
        print("Model information saved!")

def main():
    # Configuration
    DATA_DIR = r'E:\turmeric_dataset'
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    EPOCHS = 25
    FINE_TUNE_EPOCHS = 10
    
    print("=" * 60)
    print("TURMERIC DISEASE DETECTION MODEL TRAINING")
    print("=" * 60)
    
    # Initialize detector
    detector = TurmericDiseaseDetector(DATA_DIR, IMG_SIZE, BATCH_SIZE)
    
    # Prepare data
    train_ds, val_ds = detector.prepare_data()
    
    # Build model
    model = detector.build_model()
    
    # Print model summary
    print("\nModel Summary:")
    model.summary()
    
    # Train model
    history = detector.train_model(EPOCHS)
    
    # Fine-tune model
    detector.fine_tune_model(FINE_TUNE_EPOCHS)
    
    # Evaluate model
    report = detector.evaluate_model()
    
    # Plot training history
    detector.plot_training_history()
    
    # Save model info
    detector.save_model_info(report)
    
    # Save final model
    model.save('models/turmeric_disease_detector.h5')
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("Model saved as: models/turmeric_disease_detector.h5")
    print("Results saved in: results/")
    print("=" * 60)

if __name__ == "__main__":
    main()
