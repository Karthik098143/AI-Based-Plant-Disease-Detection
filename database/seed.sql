-- ============================================================================
-- AI-Based Plant Disease Detection System
-- Initial Seed Data for MySQL (plant_disease_detection)
-- ============================================================================

USE plant_disease_detection;

-- 1. Roles
INSERT INTO roles (name, description) VALUES
('admin', 'System administrator with full access to users, diseases, analytics, and logs'),
('user', 'Registered grower, student, or researcher able to scan leaves and download reports'),
('guest', 'Unauthenticated visitor with read-only access to public pages and supported plants')
ON DUPLICATE KEY UPDATE description = VALUES(description);

-- 2. Default Plants (7 Core Supported Crops)
INSERT INTO plants (name, scientific_name, category, description, is_active) VALUES
('Tomato', 'Solanum lycopersicum', 'Vegetable', 'Widely cultivated warm-season crop highly susceptible to foliar blights, leaf spots, mites, and viral infections.', 1),
('Potato', 'Solanum tuberosum', 'Vegetable', 'Major tuber crop vulnerable to fungal and oomycete blights that can rapidly defoliate fields under humid conditions.', 1),
('Pepper Bell', 'Capsicum annuum', 'Vegetable', 'Sweet bell pepper crop sensitive to bacterial leaf spots and moisture-driven foliar lesions.', 1),
('Apple', 'Malus domestica', 'Fruit', 'Temperate orchard fruit tree affected by fungal scab, rust, and fruit/leaf rot pathogens.', 1),
('Grape', 'Vitis vinifera', 'Fruit', 'Perennial vine crop susceptible to black rot, esca trunk/foliar decline, and leaf blight.', 1),
('Corn', 'Zea mays', 'Cereal', 'Staple cereal crop impacted by foliar blights, rusts, and gray leaf spot reducing photosynthetic yield.', 1),
('Strawberry', 'Fragaria x ananassa', 'Fruit', 'Low-growing berry crop prone to leaf scorch and splash-dispersed fungal pathogens.', 1)
ON DUPLICATE KEY UPDATE
    scientific_name = VALUES(scientific_name),
    category = VALUES(category),
    description = VALUES(description);

-- Note: Users (with pbkdf2:sha256 hashed passwords) and all 29 disease profiles
-- (diseases, disease_symptoms, disease_treatments) are populated idempotently via
-- `python database/init_db.py` (or automatically on Flask first run if tables are empty).
