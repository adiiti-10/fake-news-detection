-- ============================================================
-- Optional seed data for quick testing/demo purposes
-- Run AFTER schema.sql
-- ============================================================

USE fake_news_db;

INSERT INTO prediction_history (news_text, cleaned_text, prediction, confidence, model_used)
VALUES
('Scientists discover water on Mars surface confirmed by NASA rover.',
 'scientist discov water mar surfac confirm nasa rover',
 'REAL', 92.35, 'Passive Aggressive Classifier'),

('Aliens spotted landing in New York, government hides the truth!',
 'alien spot land new york govern hide truth',
 'FAKE', 88.72, 'Passive Aggressive Classifier');

INSERT INTO model_information (model_name, accuracy, precision_score, recall_score, f1_score, is_active)
VALUES
('Logistic Regression', 0.9812, 0.9805, 0.9820, 0.9812, FALSE),
('Passive Aggressive Classifier', 0.9931, 0.9928, 0.9935, 0.9931, TRUE),
('Random Forest', 0.9756, 0.9740, 0.9762, 0.9751, FALSE);
