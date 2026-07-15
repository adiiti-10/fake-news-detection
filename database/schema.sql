-- ============================================================
-- Fake News Detection System - Database Schema
-- Run this file in PHPMyAdmin (Import tab) or via MySQL CLI
-- ============================================================

-- Create the database
CREATE DATABASE IF NOT EXISTS fake_news_db
CHARACTER SET utf8mb4
COLLATE utf8mb4_unicode_ci;

USE fake_news_db;

-- ------------------------------------------------------------
-- Table: users (optional, for future authentication feature)
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(50) NOT NULL UNIQUE,
    email VARCHAR(100) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

-- ------------------------------------------------------------
-- Table: prediction_history
-- Stores every prediction made by a user through the web app
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS prediction_history (
    id INT AUTO_INCREMENT PRIMARY KEY,
    news_text TEXT NOT NULL,
    cleaned_text TEXT,
    prediction ENUM('FAKE', 'REAL') NOT NULL,
    confidence FLOAT NOT NULL,
    model_used VARCHAR(100) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

-- ------------------------------------------------------------
-- Table: model_information
-- Stores evaluation metrics for each trained model version
-- Used for dashboard comparison charts
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS model_information (
    id INT AUTO_INCREMENT PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    accuracy FLOAT NOT NULL,
    precision_score FLOAT NOT NULL,
    recall_score FLOAT NOT NULL,
    f1_score FLOAT NOT NULL,
    is_active BOOLEAN DEFAULT FALSE,
    trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

-- ------------------------------------------------------------
-- Indexes for faster dashboard queries
-- ------------------------------------------------------------
CREATE INDEX idx_prediction ON prediction_history(prediction);
CREATE INDEX idx_created_at ON prediction_history(created_at);
CREATE INDEX idx_is_active ON model_information(is_active);
