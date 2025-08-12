This repository contains a multi-label text classification model that predicts tags for programming-related questions based on their titles. The model is trained on a dataset from Stack Overflow, using Bidirectional GRUs and FastText embeddings for improved accuracy.
🚀 Features
Multi-label classification using top 10 most frequent tags
Pretrained FastText embeddings (300D) for better word representation
Bidirectional GRU model for sequence processing
Multi-GPU training support using tf.distribute.MirroredStrategy()
Threshold-based prediction filtering
📌 Dataset
The dataset consists of two CSV files:
Questions.csv → Contains question IDs and titles
Tags.csv → Contains question IDs and corresponding tags
The model filters and trains on the top 10 most frequent tags.
🛠️ Setup & Installation
1.	Install dependencies
2.	Download FastText embeddings
Download the FastText 300d-2M-subword.vec file from Facebook AI
Place it in the project directory
📊 Data Preprocessing
Merge Questions.csv and Tags.csv using the Id column
Filter for the top 10 most frequent tags
Convert tags to multi-label binary format
Tokenize and pad question titles
Split data into training and validation sets
🔥 Model Architecture
Embedding Layer (FastText 300D) → Bidirectional GRU (128) → Dropout (0.3)
→ Bidirectional GRU (64) → Dropout (0.3) → Dense (64, ReLU) → Dropout (0.3)
→ Output Layer (Sigmoid, Multi-Label Classification)
Embedding Layer: Uses FastText pretrained embeddings
Bidirectional GRUs: Captures context from both directions
Dense Layers: For feature extraction
Dropout Layers: Prevent overfitting
Output Layer: Uses sigmoid activation for multi-label classification
🚀 Training
Loss Function: BinaryCrossentropy(from_logits=False)
Optimizer: Adam(learning_rate=1e-3)
Metrics: Accuracy, AUC
Epochs: 5
Batch Size: 512
python -
history = model.fit( X_train, y_train, validation_data=(X_val, y_val), epochs=5, batch_size=512, verbose=1 )
Training Time: ~105 minutes on multi-GPU
🎯 Prediction
Convert predicted probabilities to binary labels using a threshold of 0.15
Map predictions back to original tag names
python -
y_pred = (y_pred_prob >= 0.15).astype(int)
predicted_tags = mlb.inverse_transform(y_pred)
Example Output:
Question 1: ('android', 'ios')
Question 2: ('html',)
Question 3: ('c#', 'c++', 'java')
...
📈 Results
Accuracy: ~52.94%
AUC Score: ~0.89
Loss: ~0.202
📌 Next Steps
Improve accuracy with BERT-based models
Implement self-attention mechanisms
Expand dataset beyond top 10 tags
🏆 Acknowledgments
Stack Overflow for dataset
Facebook AI for FastText embeddings
TensorFlow/Keras for deep learning framework
📜 License
This project is open-source under the MIT License.
