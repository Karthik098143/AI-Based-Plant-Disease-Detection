-- ============================================================================
-- AI-Based Plant Disease Detection System
-- Normalized MySQL Database Schema (InnoDB, utf8mb4)
-- Database: plant_disease_detection
-- ============================================================================

CREATE DATABASE IF NOT EXISTS plant_disease_detection
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE plant_disease_detection;

-- ----------------------------------------------------------------------------
-- 1. roles
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS roles (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(50) NOT NULL UNIQUE,
    description VARCHAR(255) NOT NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ----------------------------------------------------------------------------
-- 2. users
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    role_id INT NOT NULL,
    full_name VARCHAR(120) NOT NULL,
    email VARCHAR(160) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    phone VARCHAR(30) NULL,
    location VARCHAR(120) NULL,
    is_active TINYINT(1) NOT NULL DEFAULT 1,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    last_login_at DATETIME NULL,
    CONSTRAINT fk_users_role FOREIGN KEY (role_id) REFERENCES roles(id)
        ON UPDATE CASCADE ON DELETE RESTRICT,
    INDEX idx_users_email (email),
    INDEX idx_users_role_id (role_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ----------------------------------------------------------------------------
-- 3. plants
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS plants (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100) NOT NULL UNIQUE,
    scientific_name VARCHAR(150) NULL,
    category VARCHAR(60) NOT NULL DEFAULT 'Crop',
    description TEXT NOT NULL,
    image_filename VARCHAR(255) NULL,
    is_active TINYINT(1) NOT NULL DEFAULT 1,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_plants_name (name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ----------------------------------------------------------------------------
-- 4. diseases
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS diseases (
    id INT AUTO_INCREMENT PRIMARY KEY,
    plant_id INT NOT NULL,
    class_label VARCHAR(160) NOT NULL UNIQUE,
    name VARCHAR(150) NOT NULL,
    scientific_name VARCHAR(160) NULL,
    disease_category VARCHAR(80) NOT NULL,
    is_healthy TINYINT(1) NOT NULL DEFAULT 0,
    severity_level VARCHAR(40) NOT NULL DEFAULT 'Moderate',
    description TEXT NOT NULL,
    causes TEXT NOT NULL,
    prevention TEXT NOT NULL,
    agricultural_practices TEXT NOT NULL,
    expert_consultation_advice TEXT NOT NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT fk_diseases_plant FOREIGN KEY (plant_id) REFERENCES plants(id)
        ON UPDATE CASCADE ON DELETE CASCADE,
    INDEX idx_diseases_plant_id (plant_id),
    INDEX idx_diseases_class_label (class_label),
    INDEX idx_diseases_category (disease_category)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ----------------------------------------------------------------------------
-- 5. disease_symptoms
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS disease_symptoms (
    id INT AUTO_INCREMENT PRIMARY KEY,
    disease_id INT NOT NULL,
    symptom_title VARCHAR(150) NOT NULL,
    symptom_detail TEXT NOT NULL,
    affected_part VARCHAR(60) NOT NULL DEFAULT 'Leaf',
    sort_order INT NOT NULL DEFAULT 1,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_symptoms_disease FOREIGN KEY (disease_id) REFERENCES diseases(id)
        ON UPDATE CASCADE ON DELETE CASCADE,
    INDEX idx_symptoms_disease_id (disease_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ----------------------------------------------------------------------------
-- 6. disease_treatments
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS disease_treatments (
    id INT AUTO_INCREMENT PRIMARY KEY,
    disease_id INT NOT NULL,
    treatment_type VARCHAR(60) NOT NULL DEFAULT 'Cultural',
    title VARCHAR(150) NOT NULL,
    description TEXT NOT NULL,
    precaution_note TEXT NULL,
    sort_order INT NOT NULL DEFAULT 1,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_treatments_disease FOREIGN KEY (disease_id) REFERENCES diseases(id)
        ON UPDATE CASCADE ON DELETE CASCADE,
    INDEX idx_treatments_disease_id (disease_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ----------------------------------------------------------------------------
-- 7. uploaded_images
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS uploaded_images (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    original_filename VARCHAR(255) NOT NULL,
    stored_filename VARCHAR(255) NOT NULL UNIQUE,
    file_path VARCHAR(500) NOT NULL,
    mime_type VARCHAR(80) NOT NULL,
    file_size_bytes INT NOT NULL,
    width INT NULL,
    height INT NULL,
    sha256_hash VARCHAR(64) NULL,
    uploaded_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_uploads_user FOREIGN KEY (user_id) REFERENCES users(id)
        ON UPDATE CASCADE ON DELETE CASCADE,
    INDEX idx_uploads_user_id (user_id),
    INDEX idx_uploads_uploaded_at (uploaded_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ----------------------------------------------------------------------------
-- 8. detection_history
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS detection_history (
    id INT AUTO_INCREMENT PRIMARY KEY,
    detection_code VARCHAR(40) NOT NULL UNIQUE,
    user_id INT NOT NULL,
    uploaded_image_id INT NOT NULL,
    plant_id INT NULL,
    disease_id INT NULL,
    predicted_class_label VARCHAR(160) NOT NULL,
    predicted_plant_name VARCHAR(100) NOT NULL,
    predicted_disease_name VARCHAR(150) NOT NULL,
    confidence_score FLOAT NOT NULL,
    health_status VARCHAR(40) NOT NULL,
    is_low_confidence TINYINT(1) NOT NULL DEFAULT 0,
    is_unsupported TINYINT(1) NOT NULL DEFAULT 0,
    is_demo_prediction TINYINT(1) NOT NULL DEFAULT 0,
    top_predictions_json TEXT NULL,
    inference_time_ms INT NULL,
    notes TEXT NULL,
    detected_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_detection_user FOREIGN KEY (user_id) REFERENCES users(id)
        ON UPDATE CASCADE ON DELETE CASCADE,
    CONSTRAINT fk_detection_image FOREIGN KEY (uploaded_image_id) REFERENCES uploaded_images(id)
        ON UPDATE CASCADE ON DELETE CASCADE,
    CONSTRAINT fk_detection_plant FOREIGN KEY (plant_id) REFERENCES plants(id)
        ON UPDATE CASCADE ON DELETE SET NULL,
    CONSTRAINT fk_detection_disease FOREIGN KEY (disease_id) REFERENCES diseases(id)
        ON UPDATE CASCADE ON DELETE SET NULL,
    INDEX idx_detection_user_id (user_id),
    INDEX idx_detection_plant_id (plant_id),
    INDEX idx_detection_disease_id (disease_id),
    INDEX idx_detection_detected_at (detected_at),
    INDEX idx_detection_health_status (health_status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ----------------------------------------------------------------------------
-- 9. feedback
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS feedback (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    detection_id INT NOT NULL,
    rating TINYINT NOT NULL,
    is_accurate TINYINT(1) NULL,
    comments TEXT NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_feedback_user FOREIGN KEY (user_id) REFERENCES users(id)
        ON UPDATE CASCADE ON DELETE CASCADE,
    CONSTRAINT fk_feedback_detection FOREIGN KEY (detection_id) REFERENCES detection_history(id)
        ON UPDATE CASCADE ON DELETE CASCADE,
    CONSTRAINT chk_feedback_rating CHECK (rating BETWEEN 1 AND 5),
    INDEX idx_feedback_detection_id (detection_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ----------------------------------------------------------------------------
-- 10. system_logs
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS system_logs (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NULL,
    action VARCHAR(80) NOT NULL,
    entity_type VARCHAR(60) NULL,
    entity_id INT NULL,
    details TEXT NULL,
    ip_address VARCHAR(64) NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'INFO',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_logs_user FOREIGN KEY (user_id) REFERENCES users(id)
        ON UPDATE CASCADE ON DELETE SET NULL,
    INDEX idx_logs_user_id (user_id),
    INDEX idx_logs_action (action),
    INDEX idx_logs_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
