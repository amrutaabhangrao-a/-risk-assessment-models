# Import required libraries
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import joblib
import os

# Suppress CatBoost widget warnings
os.environ['CATBOOST_DISABLE_WIDGET'] = '1'

class CancerRiskPredictor:
    """
    Cancer Risk Prediction Model using CatBoost
    Based on the BMJ Oncology paper with XGBoost implementation
    """
    
    def __init__(self):
        self.model = None
        self.calibrator = None
        self.scaler = StandardScaler()
        self.feature_importance = {}
        self.feature_names = None
        self.categorical_features = []
        self.patient_database = {}
        self.patient_df = None
        
        # Features to exclude
        self.excluded_features = ['WHR', 'KUB', 'Cancer', 'papsmear']
        
        # Gender-specific features
        self.gender_specific = {
            'male': ['PSA'],
            'female': ['CA-125', 'CA 15-3']
        }
        
        # Categorical features
        self.categorical_feature_names = ['Has_Cancer_Family_History', 'HBV', 'EBV']
        
        # Essential features
        self.essential_features = ['Age', 'AFP', 'CEA']
        
        # Complete list of all features
        self.all_features = [
            'Has_Cancer_Family_History', 'Age', 'AFP', 'CEA', 'CA-125', 'CA 19-9', 
            'CA 15-3', 'PSA', 'GGT', 'AST', 'ALT', 'ALP', 'ALB', 'GLO', 
            'Total Protein', 'Bilirubin', 'HCT', 'PLA', 'RDW', 'MCH', 'HB', 
            'CHOL', 'HDL', 'LDL', 'Triglycerides', 'CRE', 'UA', 'Urea', 
            'Sodium', 'Potassium', 'Chloride', 'Calcium', 'Bicarbonate', 'Glucose', 
            'HBV', 'EBV'
        ]
        
        # Risk cap
        self.max_risk_cap = 100
        self.base_population_risk = 2.3

        # Scorer version — increment this whenever calculate_risk_score_from_features
        # or feature_risk_config thresholds are meaningfully changed.  A saved model
        # trained on an older version is automatically retrained on next startup.
        self.SCORER_VERSION = 3
        
        # Risk thresholds
        self.risk_thresholds = {
            'high': 65,
            'moderate': 30,
            'low': 0
        }
        
        # UPDATED: Define normal ranges and risk weights with better moderate risk detection
        self.feature_risk_config = {
            'Age': {'normal_max': 40, 'moderate_start': 50, 'high_start': 60, 'weight': 15},
            'AFP': {'normal_max': 5, 'moderate_start': 5, 'high_start': 10, 'very_high_start': 20, 'weight': 18},
            'CEA': {'normal_max': 3, 'moderate_start': 3, 'high_start': 5, 'very_high_start': 10, 'weight': 18},
            'CA-125': {'normal_max': 35, 'moderate_start': 35, 'high_start': 100, 'very_high_start': 200, 'weight': 18},
            'CA 19-9': {'normal_max': 37, 'moderate_start': 37, 'high_start': 100, 'very_high_start': 150, 'weight': 16},
            'CA 15-3': {'normal_max': 25, 'moderate_start': 25, 'high_start': 50, 'very_high_start': 100, 'weight': 12},
            'PSA': {'normal_max': 4, 'moderate_start': 4, 'high_start': 10, 'very_high_start': 20, 'weight': 15},
            'GGT': {'normal_max': 40, 'moderate_start': 40, 'high_start': 80, 'very_high_start': 150, 'weight': 10},
            'AST': {'normal_max': 35, 'moderate_start': 35, 'high_start': 60, 'very_high_start': 100, 'weight': 10},
            'ALT': {'normal_max': 35, 'moderate_start': 35, 'high_start': 60, 'very_high_start': 100, 'weight': 10},
            'ALP': {'normal_max': 120, 'moderate_start': 120, 'high_start': 200, 'very_high_start': 300, 'weight': 7},
            'ALB': {'normal_min': 3.5, 'normal_max': 5.0, 'low_start': 3.0, 'very_low_start': 2.5, 'weight': 8, 'direction': 'low', 'unit': 'g/dL'},
            'GLO': {'normal_min': 2.0, 'normal_max': 3.5, 'high_start': 4.0, 'very_high_start': 5.0, 'weight': 4, 'unit': 'g/dL'},
            'Total Protein': {'normal_min': 6.0, 'normal_max': 8.3, 'weight': 2, 'unit': 'g/dL'},
            'Bilirubin': {'normal_max': 1.2, 'moderate_start': 1.2, 'high_start': 2.0, 'very_high_start': 3.0, 'weight': 4},
            'HCT': {'normal_min': 0.36, 'normal_max': 0.48, 'low_start': 0.30, 'very_low_start': 0.25, 'weight': 6, 'direction': 'low'},
            'PLA': {'normal_min': 150, 'normal_max': 450, 'high_start': 500, 'very_high_start': 600, 'low_start': 100, 'weight': 4},
            'RDW': {'normal_max': 14.5, 'moderate_start': 14.5, 'high_start': 16, 'very_high_start': 18, 'weight': 4},
            'MCH': {'normal_min': 27, 'normal_max': 33, 'weight': 2},
            'HB': {'normal_min': 12, 'normal_max': 16, 'low_start': 10, 'very_low_start': 8, 'weight': 4, 'direction': 'low'},
            'CHOL': {'normal_max': 200, 'moderate_start': 200, 'high_start': 240, 'very_high_start': 300, 'weight': 8},
            'HDL': {'normal_min': 40, 'normal_max': 60, 'low_start': 35, 'very_low_start': 30, 'weight': 10, 'direction': 'low'},
            'LDL': {'normal_max': 100, 'moderate_start': 100, 'high_start': 160, 'very_high_start': 200, 'weight': 8},
            'Triglycerides': {'normal_max': 150, 'moderate_start': 150, 'high_start': 200, 'very_high_start': 400, 'weight': 12},
            'CRE': {'normal_min': 0.5, 'normal_max': 1.1, 'high_start': 1.3, 'weight': 2},
            'UA': {'normal_min': 2.4, 'normal_max': 6.0, 'high_start': 7.0, 'very_high_start': 9.0, 'weight': 4},
            'Urea': {'normal_min': 7, 'normal_max': 20, 'moderate_start': 22, 'high_start': 25, 'very_high_start': 35, 'weight': 15},
            'Sodium': {'normal_min': 135, 'normal_max': 145, 'high_start': 146, 'very_high_start': 150, 'low_start': 130, 'weight': 8},
            'Potassium': {'normal_min': 3.5, 'normal_max': 5.1, 'weight': 1},
            'Chloride': {'normal_min': 98, 'normal_max': 107, 'weight': 1},
            'Calcium': {'normal_min': 8.5, 'normal_max': 10.2, 'weight': 1},
            'Bicarbonate': {'normal_min': 22, 'normal_max': 29, 'weight': 1},
            'Glucose': {'normal_max': 100, 'moderate_start': 100, 'high_start': 126, 'very_high_start': 200, 'weight': 8},
            'HBV': {'is_categorical': True, 'weight': 12},
            'EBV': {'is_categorical': True, 'weight': 4},
            'Has_Cancer_Family_History': {'is_categorical': True, 'weight': 15}
        }
        
        # Normal ranges for display
        self.normal_ranges = {
            'Age': {'min': 0, 'max': 40, 'unit': 'years'},
            'AFP': {'min': 0, 'max': 5, 'unit': 'ng/mL'},
            'CEA': {'min': 0, 'max': 3, 'unit': 'ng/mL'},
            'CA-125': {'min': 0, 'max': 35, 'unit': 'U/mL'},
            'CA 19-9': {'min': 0, 'max': 37, 'unit': 'U/mL'},
            'CA 15-3': {'min': 0, 'max': 25, 'unit': 'U/mL'},
            'PSA': {'min': 0, 'max': 4, 'unit': 'ng/mL'},
            'GGT': {'min': 0, 'max': 40, 'unit': 'IU/L'},
            'AST': {'min': 0, 'max': 35, 'unit': 'IU/L'},
            'ALT': {'min': 0, 'max': 35, 'unit': 'IU/L'},
            'ALP': {'min': 30, 'max': 120, 'unit': 'IU/L'},
            'ALB': {'min': 3.5, 'max': 5.0, 'unit': 'g/dL'},
            'GLO': {'min': 2.0, 'max': 3.5, 'unit': 'g/dL'},
            'Total Protein': {'min': 6.0, 'max': 8.3, 'unit': 'g/dL'},
            'Bilirubin': {'min': 0.1, 'max': 1.2, 'unit': 'mg/dL'},
            'HCT': {'min': 0.36, 'max': 0.48, 'unit': '%'},
            'PLA': {'min': 150, 'max': 450, 'unit': '10³/L'},
            'RDW': {'min': 11.5, 'max': 14.5, 'unit': '%'},
            'MCH': {'min': 27, 'max': 33, 'unit': 'pg'},
            'HB': {'min': 12, 'max': 16, 'unit': 'g/dL'},
            'CHOL': {'min': 125, 'max': 200, 'unit': 'mg/dL'},
            'HDL': {'min': 40, 'max': 60, 'unit': 'mg/dL'},
            'LDL': {'min': 0, 'max': 100, 'unit': 'mg/dL'},
            'Triglycerides': {'min': 0, 'max': 150, 'unit': 'mg/dL'},
            'CRE': {'min': 0.5, 'max': 1.1, 'unit': 'mg/dL'},
            'UA': {'min': 2.4, 'max': 6.0, 'unit': 'mg/dL'},
            'Urea': {'min': 7, 'max': 20, 'unit': 'mg/dL'},
            'Sodium': {'min': 135, 'max': 145, 'unit': 'mmol/L'},
            'Potassium': {'min': 3.5, 'max': 5.1, 'unit': 'mmol/L'},
            'Chloride': {'min': 98, 'max': 107, 'unit': 'mmol/L'},
            'Calcium': {'min': 8.5, 'max': 10.2, 'unit': 'mg/dL'},
            'Bicarbonate': {'min': 22, 'max': 29, 'unit': 'mmol/L'},
            'Glucose': {'min': 70, 'max': 100, 'unit': 'mg/dL'},
            'HBV': {'min': 0, 'max': 0, 'unit': 'reactive/non-reactive'},
            'EBV': {'min': 0, 'max': 0, 'unit': 'reactive/non-reactive'},
            'Has_Cancer_Family_History': {'min': 0, 'max': 0, 'unit': 'yes/no'}
        }
    
    def load_patient_data(self, csv_file):
        """Load patient data from CSV file"""
        print(f"Loading patient data from {csv_file}...")
        self.patient_df = pd.read_csv(csv_file)
        
        self.patient_df['Patient_ID'] = self.patient_df['Patient_ID'].astype(str)
        
        for col in self.patient_df.columns:
            if col != 'Patient_ID' and col not in self.categorical_feature_names:
                self.patient_df[col] = pd.to_numeric(self.patient_df[col], errors='coerce')
        
        for col in self.categorical_feature_names:
            if col in self.patient_df.columns:
                self.patient_df[col] = self.patient_df[col].fillna(0).astype(str)
        
        self.patient_database = {}
        for _, row in self.patient_df.iterrows():
            patient_id = row['Patient_ID']
            patient_data = row.to_dict()
            for key, value in patient_data.items():
                if pd.isna(value):
                    patient_data[key] = None
            self.patient_database[patient_id] = patient_data
        
        print(f"Loaded {len(self.patient_database)} patients")
        print("Determining gender from available markers...")
        self.determine_gender_from_markers()
        
        return self.patient_df
    
    def determine_gender_from_markers(self):
        """Determine gender based on available markers"""
        def get_gender(row):
            has_psa = not pd.isna(row.get('PSA', np.nan))
            has_ca125 = not pd.isna(row.get('CA-125', np.nan))
            has_ca153 = not pd.isna(row.get('CA 15-3', np.nan))
            
            if has_psa and not (has_ca125 or has_ca153):
                return 'male'
            elif (has_ca125 or has_ca153) and not has_psa:
                return 'female'
            else:
                return 'unknown'
        
        genders = []
        for _, row in self.patient_df.iterrows():
            gender = get_gender(row)
            genders.append(gender)
            patient_id = str(row['Patient_ID'])
            if patient_id in self.patient_database:
                self.patient_database[patient_id]['Gender'] = gender
        
        self.patient_df['Gender'] = genders
        gender_counts = self.patient_df['Gender'].value_counts()
        print(f"Gender distribution: {gender_counts.to_dict()}")
    
    def check_data_sufficiency(self, patient_data, gender):
        """Check if we have sufficient data for reliable prediction"""
        missing_features = []
        
        for feature in self.essential_features:
            value = patient_data.get(feature)
            if value is None or pd.isna(value) or value == '':
                missing_features.append(feature)
        
        if len(missing_features) > 1:
            return False, f"Insufficient data. Missing essential features: {', '.join(missing_features)}"
        
        return True, "Sufficient data for prediction"
    
    def calculate_risk_score_from_features(self, patient_data):
        """
        Calculate a risk score based on all available features.

        Three bugs were fixed versus the original implementation:

        BUG 1 — Dynamic denominator crushed moderate patients:
          The original divided by (total_weight * 3), assuming every feature
          is simultaneously at maximum risk. With ~35 features mostly normal
          the denominator (~750) reduced moderate patients to 2-3%.
          FIX: Use a FIXED CALIBRATION DIVISOR of 90, tuned so that:
            • Fully normal patient              → ~2.3% (LOW)
            • 4-6 moderate/elevated flags       → ~35-55% (MODERATE)
            • Many very-high critical markers   → 65%+  (HIGH)

        BUG 2 — Categorical features silently skipped:
          String values like "Non-reactive" caused float() to throw before
          the categorical branch was ever reached, so HBV/EBV/family history
          were silently dropped.
          FIX: Check is_categorical BEFORE attempting float conversion.

        BUG 3 — direction='low' features incorrectly penalised high values:
          Features like HDL where LOW is dangerous were also penalising values
          ABOVE the normal range (e.g. HDL=89 was flagged as risky). Being
          above normal for a protective marker is not a cancer risk.
          FIX: Remove the above-normal penalty for direction='low' features.
        """
        CALIBRATION_DIVISOR = 90.0
        weighted_abnormality = 0.0

        for feature, config in self.feature_risk_config.items():
            if feature not in patient_data or pd.isna(patient_data.get(feature)):
                continue

            raw_value = patient_data[feature]
            weight = config.get('weight', 5)

            # ── BUG 2 FIX: check categorical BEFORE float() conversion ────────
            if config.get('is_categorical', False):
                s = str(raw_value).lower().strip()
                is_positive = s in ['1', 'true', 'reactive', 'positive', 'yes']
                weighted_abnormality += weight * (1.0 if is_positive else 0.0)
                continue

            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                continue

            # ── Features where LOWER values are worse ────────────────────────
            if config.get('direction') == 'low':
                very_low = config.get('very_low_start')
                low      = config.get('low_start', config.get('normal_min', 0))
                norm_min = config.get('normal_min', 0)

                if very_low is not None and value < very_low:
                    ratio = 1.0    # extremely low → critical
                elif value < low:
                    ratio = 0.67   # severely low  → high risk
                elif value < norm_min:
                    ratio = 0.33   # moderately low → moderate
                else:
                    # BUG 3 FIX: above normal_max for a protective marker (e.g.
                    # HDL=89) is NOT a cancer risk — do not penalise it
                    ratio = 0.0

            # ── Features where HIGHER values are worse ────────────────────────
            else:
                very_high = config.get('very_high_start')
                high      = config.get('high_start')
                moderate  = config.get('moderate_start')
                norm_min  = config.get('normal_min', 0)

                if very_high is not None and value > very_high:
                    ratio = 1.0    # extremely high → critical
                elif high is not None and value > high:
                    ratio = 0.67   # severely high  → high risk
                elif moderate is not None and value > moderate:
                    ratio = 0.33   # moderately elevated → moderate
                elif value < norm_min:
                    ratio = 0.165  # slightly low → minor risk
                else:
                    ratio = 0.0    # normal

            weighted_abnormality += weight * ratio

        # ── Normalise to 0-100 using fixed calibration divisor ───────────────
        normalized_score = (weighted_abnormality / CALIBRATION_DIVISOR) * 100
        normalized_score += self.base_population_risk   # baseline for normal patients
        return min(normalized_score, 100)

    def get_feature_status(self, feature, value):
        """Determine if a feature value is normal, moderate, or high risk"""
        if value is None or pd.isna(value) or value == '':
            return "UNKNOWN", "Data not available"
        
        try:
            value = float(value)
        except:
            return "UNKNOWN", "Invalid value"
        
        # Get feature config
        config = self.feature_risk_config.get(feature, {})
        normal_range = self.normal_ranges.get(feature, {})
        
        # Handle categorical features
        if config.get('is_categorical', False):
            if value == 1 or str(value) == '1' or str(value).lower() in ['true', 'reactive', 'positive']:
                return "HIGH", f"Positive/Reactive - significantly increases risk"
            else:
                return "NORMAL", f"Negative/Non-reactive - normal"
        
        # Handle features where lower is worse
        if config.get('direction') == 'low':
            if 'very_low_start' in config and value < config['very_low_start']:
                return "HIGH", f"Extremely low ({value} {normal_range.get('unit', '')}) - critically increases risk"
            elif value < config.get('low_start', config.get('normal_min', 0)):
                return "HIGH", f"Very low ({value} {normal_range.get('unit', '')}) - significantly increases risk"
            elif value < config.get('normal_min', 0):
                return "MODERATE", f"Low ({value} {normal_range.get('unit', '')}) - moderately increases risk"
            elif value > config.get('normal_max', float('inf')):
                return "MODERATE", f"High ({value} {normal_range.get('unit', '')}) - moderately increases risk"
            else:
                return "NORMAL", f"Normal ({value} {normal_range.get('unit', '')})"
        
        # Handle features where higher is worse
        else:
            if 'very_high_start' in config and value > config['very_high_start']:
                return "HIGH", f"Extremely high ({value} {normal_range.get('unit', '')}) - critically increases risk"
            elif 'high_start' in config and value > config['high_start']:
                return "HIGH", f"Very high ({value} {normal_range.get('unit', '')}) - significantly increases risk"
            elif 'moderate_start' in config and value > config['moderate_start']:
                return "MODERATE", f"Moderately elevated ({value} {normal_range.get('unit', '')}) - moderately increases risk"
            elif value < config.get('normal_min', 0):
                return "MODERATE", f"Low ({value} {normal_range.get('unit', '')}) - moderately increases risk"
            else:
                return "NORMAL", f"Normal ({value} {normal_range.get('unit', '')})"
    
    def train_model(self, X_train, y_train, X_val=None, y_val=None):
        """Train CatBoost model"""
        X_train = X_train.copy()
        if X_val is not None:
            X_val = X_val.copy()
        
        # Convert all columns to numeric
        for col in X_train.columns:
            if col not in self.categorical_feature_names:
                X_train[col] = pd.to_numeric(X_train[col], errors='coerce')
                if X_val is not None and col in X_val.columns:
                    X_val[col] = pd.to_numeric(X_val[col], errors='coerce')
        
        # Fill NaN with median
        for col in X_train.columns:
            if col not in self.categorical_feature_names:
                median_val = X_train[col].median()
                if pd.isna(median_val):
                    median_val = 0
                X_train[col] = X_train[col].fillna(median_val)
                if X_val is not None and col in X_val.columns:
                    X_val[col] = X_val[col].fillna(median_val)
        
        # Handle categorical features
        for col in self.categorical_feature_names:
            if col in X_train.columns:
                X_train[col] = X_train[col].fillna('0').astype(str)
                if X_val is not None and col in X_val.columns:
                    X_val[col] = X_val[col].fillna('0').astype(str)
        
        # Identify categorical features indices
        categorical_features_indices = []
        for i, col in enumerate(X_train.columns):
            if col in self.categorical_feature_names:
                categorical_features_indices.append(i)
        
        # Initialize CatBoost
        model = CatBoostClassifier(
            iterations=500,
            learning_rate=0.05,
            depth=4,
            l2_leaf_reg=3,
            random_seed=42,
            eval_metric='AUC',
            auto_class_weights='Balanced',
            verbose=50,
            early_stopping_rounds=50,
            task_type='CPU',
            loss_function='Logloss',
            cat_features=categorical_features_indices if categorical_features_indices else None,
            allow_writing_files=False,
            train_dir='catboost_info',
            bootstrap_type='Bernoulli',
            subsample=0.8
        )
        
        if X_val is not None and y_val is not None:
            model.fit(
                X_train, y_train,
                eval_set=(X_val, y_val),
                use_best_model=True,
                verbose_eval=50,
                plot=False
            )
        else:
            model.fit(X_train, y_train, verbose=50)
        
        self.model = model
        self.feature_names = X_train.columns.tolist()
        self.categorical_features = categorical_features_indices
        
        self.feature_importance = dict(zip(
            self.feature_names,
            model.feature_importances_
        ))
        
        print("Model training complete.")
        return model
    
    def calibrate_model(self, X_calib, y_calib):
        """Calibrate the model probabilities"""
        print("Calibrating model probabilities...")
        
        X_calib = X_calib.copy()
        
        for col in self.categorical_feature_names:
            if col in X_calib.columns:
                X_calib[col] = X_calib[col].fillna('0').astype(str)
        
        raw_probs = self.model.predict_proba(X_calib)[:, 1]
        raw_probs = raw_probs.reshape(-1, 1)
        
        self.calibrator = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000)
        self.calibrator.fit(raw_probs, y_calib)
        
        print("Calibration complete.")
        return self.calibrator
    
    def calibrate_risk_score(self, raw_probability):
        """
        Calibrate raw probability to realistic risk score on 0-100 scale
        """
        # More conservative scaling at the top end
        if raw_probability > 95:
            scaled = 75 + (raw_probability - 95) * 0.5  # 75-80%
        elif raw_probability > 85:
            scaled = 65 + (raw_probability - 85) * 0.6  # 65-75%
        elif raw_probability > 70:
            scaled = 50 + (raw_probability - 70) * 0.7  # 50-65%
        elif raw_probability > 50:
            scaled = 35 + (raw_probability - 50) * 0.6  # 35-50%
        elif raw_probability > 30:
            scaled = 20 + (raw_probability - 30) * 0.5  # 20-35%
        elif raw_probability > 15:
            scaled = 10 + (raw_probability - 15) * 0.6  # 10-20%
        elif raw_probability > 5:
            scaled = 4 + (raw_probability - 5) * 0.7   # 4-10%
        else:
            scaled = max(raw_probability * 0.6, 0.5)    # 0-4%
        
        final_score = min(scaled, self.max_risk_cap)
        final_score = max(final_score, 0.5)
        return final_score
    
    def predict_risk(self, patient_data, patient_id=None):
        """Predict cancer risk and identify ALL feature statuses"""
        if self.model is None:
            raise ValueError("Model not trained yet.")
        
        gender = patient_data.get('Gender', 'unknown')
        sufficient, message = self.check_data_sufficiency(patient_data, gender)
        
        if not sufficient:
            # Even with insufficient data, try to provide a basic assessment
            risk_score = self.calculate_fallback_risk(patient_data, gender)
            risk_level = 'INSUFFICIENT DATA - ESTIMATE'
            recommendation = 'Please provide more clinical data for accurate risk assessment.'
            
            # Get status for available features
            all_features = []
            for feature in self.all_features:
                if feature in patient_data and not pd.isna(patient_data.get(feature)) and patient_data.get(feature) != '':
                    value = patient_data[feature]
                    status, description = self.get_feature_status(feature, value)
                    all_features.append({
                        'feature': feature,
                        'value': value,
                        'status': status,
                        'description': description
                    })
            
            return {
                'patient_id': patient_id or 'MANUAL_ENTRY',
                'risk_score': round(float(risk_score), 1),
                'risk_level': risk_level,
                'message': message,
                'all_features': all_features,
                'recommendation': recommendation,
                'gender': gender
            }
        
        # Prepare data for prediction
        patient_df = pd.DataFrame([patient_data])
        
        # Ensure all required features are present
        for feature in self.all_features:
            if feature not in patient_df.columns:
                patient_df[feature] = np.nan
        
        # Reorder columns to match training data
        patient_df = patient_df[self.all_features]
        
        # Handle numeric features
        for feature in self.all_features:
            if feature not in self.categorical_feature_names:
                patient_df[feature] = pd.to_numeric(patient_df[feature], errors='coerce')
                patient_df[feature] = patient_df[feature].fillna(0)
        
        # Handle categorical features
        for feature in self.categorical_feature_names:
            if feature in patient_df.columns:
                val = patient_df[feature].iloc[0]
                if pd.isna(val) or val == '':
                    patient_df[feature] = '0'
                else:
                    val_str = str(val).lower().strip()
                    if val_str in ['reactive', 'positive', 'true', '1']:
                        patient_df[feature] = '1'
                    else:
                        patient_df[feature] = '0'
        
        # Get prediction
        try:
            raw_probability = self.model.predict_proba(patient_df)[0, 1] * 100

            if self.calibrator is not None:
                raw_prob_reshaped = np.array([[raw_probability / 100]])
                calibrated_prob = self.calibrator.predict_proba(raw_prob_reshaped)[0, 1] * 100
                model_score = (raw_probability * 0.3 + calibrated_prob * 0.7)
            else:
                model_score = raw_probability

            model_score = self.calibrate_risk_score(model_score)

            # The CatBoost model was trained on synthetic labels derived from the
            # original (buggy) rule-based scorer, so it under-predicts moderate-risk
            # patients — outputting low probabilities for patients with several
            # borderline-abnormal labs and risk factors.
            #
            # FIX: compute the corrected rule-based score independently and take
            # the MAX of the two. This means:
            #   • If the model correctly identifies high/low risk → unchanged
            #   • If the model misses a moderate patient the rules catch → elevated
            #   • A patient cannot be called low-risk when multiple clinical rules
            #     independently flag moderate concern
            rule_score = self.calculate_risk_score_from_features(patient_data)
            risk_score = max(model_score, rule_score)

        except Exception as e:
            print(f"Prediction error: {e}, using fallback")
            risk_score = self.calculate_fallback_risk(patient_data, gender)
        
        # Determine risk level
        if risk_score >= self.risk_thresholds['high']:
            risk_level = 'HIGH RISK'
            recommendation = 'Immediate consultation with oncologist recommended. This indicates critically elevated risk factors.'
        elif risk_score >= self.risk_thresholds['moderate']:
            risk_level = 'MODERATE RISK'
            recommendation = 'Follow-up with primary care physician soon. Multiple risk factors detected.'
        else:
            risk_level = 'LOW RISK'
            recommendation = 'Continue regular check-ups. Your risk profile appears favorable.'
        
        # Get status for ALL available features
        all_features = []
        for feature in self.all_features:
            if feature in patient_data and not pd.isna(patient_data.get(feature)) and patient_data.get(feature) != '':
                value = patient_data[feature]
                status, description = self.get_feature_status(feature, value)
                all_features.append({
                    'feature': feature,
                    'value': value,
                    'status': status,
                    'description': description
                })
        
        # Sort features by risk status
        status_order = {'HIGH': 0, 'MODERATE': 1, 'NORMAL': 2, 'UNKNOWN': 3}
        all_features.sort(key=lambda x: status_order.get(x['status'], 4))
        
        return {
            'patient_id': patient_id or 'MANUAL_ENTRY',
            'risk_score': round(float(risk_score), 1),
            'risk_level': risk_level,
            'message': message,
            'all_features': all_features,
            'recommendation': recommendation,
            'gender': gender
        }
    
    def calculate_fallback_risk(self, patient_data, gender):
        """Calculate risk score using rule-based approach"""
        return self.calculate_risk_score_from_features(patient_data)
    
    def save_model(self, filepath):
        """Save model — also stores scorer_version so stale models are auto-detected"""
        joblib.dump({
            'model': self.model,
            'calibrator': self.calibrator,
            'scaler': self.scaler,
            'feature_names': self.all_features,
            'feature_importance': self.feature_importance,
            'categorical_features': self.categorical_features,
            'categorical_feature_names': self.categorical_feature_names,
            'scorer_version': self.SCORER_VERSION,
        }, filepath)
    
    def load_model(self, filepath):
        """Load model. Returns the saved scorer_version (0 if unknown)."""
        data = joblib.load(filepath)
        self.model = data['model']
        self.calibrator = data.get('calibrator')
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.feature_importance = data['feature_importance']
        self.categorical_features = data.get('categorical_features', [])
        self.categorical_feature_names = data.get('categorical_feature_names', [])
        return data.get('scorer_version', 0)   # 0 = old model, no version stored


def train_with_real_data(predictor, csv_file):
    """
    Train CatBoost model using patient data.

    Label generation (when no real Cancer column exists):
        Uses the CURRENT fixed calculate_risk_score_from_features to build
        synthetic binary labels, so the model learns the same risk logic the
        rules enforce.  Top-15% risk scorers are labelled positive.

    The trained model is tagged with predictor.SCORER_VERSION so that if the
    scorer is improved in the future, main() will detect the mismatch and
    automatically retrain instead of loading the stale .pkl file.
    """
    print(f"Loading data from {csv_file} for training...")
    df = pd.read_csv(csv_file)

    df['Patient_ID'] = df['Patient_ID'].astype(str)

    for col in df.columns:
        if col != 'Patient_ID' and col not in predictor.categorical_feature_names:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    for col in predictor.categorical_feature_names:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(str)

    using_real_labels = 'Cancer' in df.columns
    if not using_real_labels:
        print("No 'Cancer' column found — generating synthetic labels from ")
        print(f"  fixed rule-based scorer (version {predictor.SCORER_VERSION})...")

        risk_scores = []
        for _, row in df.iterrows():
            patient_data = row.to_dict()
            risk_score = predictor.calculate_risk_score_from_features(patient_data)
            risk_scores.append(risk_score)

        risk_scores = np.array(risk_scores)
        high_risk_threshold = np.percentile(risk_scores, 85)
        df['Cancer'] = (risk_scores > high_risk_threshold).astype(int)

        print(f"  Synthetic positives : {df['Cancer'].sum()} ({df['Cancer'].mean()*100:.1f}%)")
        print(f"  Risk score range    : [{risk_scores.min():.1f}, {risk_scores.max():.1f}]")
        print(f"  Positive threshold  : >{high_risk_threshold:.1f}%")
    else:
        print(f"Using real Cancer labels — {df['Cancer'].sum()} positives ({df['Cancer'].mean()*100:.1f}%)")

    # Use all features for training
    feature_cols = [col for col in df.columns if col in predictor.all_features]
    X = df[feature_cols].copy()
    y = df['Cancer']

    X_temp, X_calib, y_temp, y_calib = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
    )

    print("Training CatBoost model...")
    predictor.train_model(X_train, y_train, X_val, y_val)
    predictor.calibrate_model(X_calib, y_calib)

    if len(np.unique(y_val)) > 1:
        y_pred_prob = predictor.model.predict_proba(X_val)[:, 1]
        auc_score = roc_auc_score(y_val, y_pred_prob)
        print(f"  Validation AUC: {auc_score:.3f}")

    label_source = 'real labels' if using_real_labels else f'synthetic labels (scorer v{predictor.SCORER_VERSION})'
    print(f"\n✅ CatBoost trained on {label_source}")
    return predictor


def interactive_prediction(predictor):
    """Interactive interface for risk prediction"""
    print("\n" + "="*60)
    print("CANCER RISK PREDICTION SYSTEM")
    print("="*60)
    print(f"Total patients in database: {len(predictor.patient_database)}")
    print(f"\n📊 Risk Scale (0-100%):")
    print(f"   • LOW RISK: 0-30%")
    print(f"   • MODERATE RISK: 30-65%")
    print(f"   • HIGH RISK: 65-100%")
    print(f"\nThe system uses ALL {len(predictor.all_features)} features for prediction")
    
    while True:
        print("\nOptions:")
        print("1. Enter Patient ID (from database)")
        print("2. Enter New Patient Data Manually (any patient)")
        print("3. Show sample patient IDs")
        print("4. Exit")
        
        try:
            choice = input("\nSelect option (1-4): ").strip()
            
            if choice == '1':
                patient_id = input("Enter Patient ID: ").strip()
                
                found_patient = None
                found_id = None
                
                if patient_id in predictor.patient_database:
                    found_patient = predictor.patient_database[patient_id]
                    found_id = patient_id
                else:
                    for pid in predictor.patient_database.keys():
                        if str(pid).lower() == patient_id.lower():
                            found_patient = predictor.patient_database[pid]
                            found_id = pid
                            break
                
                if found_patient:
                    print(f"\nPatient {found_id} found. Analyzing...")
                    result = predictor.predict_risk(found_patient, found_id)
                    display_results(result)
                else:
                    print(f"\nPatient ID {patient_id} not found in database.")
                
            elif choice == '2':
                print("\n" + "="*60)
                print("ENTER NEW PATIENT DATA")
                print("="*60)
                print("(Press Enter to skip any field)")
                
                gender = input("\nGender (male/female/unknown): ").strip().lower()
                if gender not in ['male', 'female', 'unknown']:
                    gender = 'unknown'
                
                patient_data = {'Gender': gender}
                
                print("\n SECTION 1: ESSENTIAL INFORMATION")
                print("-" * 40)
                
                age_input = input("Age (years): ").strip()
                if age_input:
                    try:
                        patient_data['Age'] = float(age_input)
                    except:
                        print("  Invalid age, skipping...")
                
                afp_input = input("AFP (ng/mL) - normal <5: ").strip()
                if afp_input:
                    try:
                        patient_data['AFP'] = float(afp_input)
                    except:
                        print("  Invalid AFP, skipping...")
                
                cea_input = input("CEA (ng/mL) - normal <3: ").strip()
                if cea_input:
                    try:
                        patient_data['CEA'] = float(cea_input)
                    except:
                        print("  Invalid CEA, skipping...")
                
                print("\n SECTION 2: TUMOR MARKERS")
                print("-" * 40)
                
                ca125_input = input("CA-125 (U/mL) - normal <35: ").strip()
                if ca125_input:
                    try:
                        patient_data['CA-125'] = float(ca125_input)
                    except:
                        print("  Invalid CA-125, skipping...")
                
                ca199_input = input("CA 19-9 (U/mL) - normal <37: ").strip()
                if ca199_input:
                    try:
                        patient_data['CA 19-9'] = float(ca199_input)
                    except:
                        print("  Invalid CA 19-9, skipping...")
                
                ca153_input = input("CA 15-3 (U/mL) - normal <25: ").strip()
                if ca153_input:
                    try:
                        patient_data['CA 15-3'] = float(ca153_input)
                    except:
                        print("  Invalid CA 15-3, skipping...")
                
                if gender == 'male':
                    psa_input = input("PSA (ng/mL) - normal <4: ").strip()
                    if psa_input:
                        try:
                            patient_data['PSA'] = float(psa_input)
                        except:
                            print("  Invalid PSA, skipping...")
                
                print("\n SECTION 3: LIVER FUNCTION TESTS")
                print("-" * 40)
                
                ggt_input = input("GGT (IU/L) - normal <40: ").strip()
                if ggt_input:
                    try:
                        patient_data['GGT'] = float(ggt_input)
                    except:
                        print("  Invalid GGT, skipping...")
                
                ast_input = input("AST (IU/L) - normal <35: ").strip()
                if ast_input:
                    try:
                        patient_data['AST'] = float(ast_input)
                    except:
                        print("  Invalid AST, skipping...")
                
                alt_input = input("ALT (IU/L) - normal <35: ").strip()
                if alt_input:
                    try:
                        patient_data['ALT'] = float(alt_input)
                    except:
                        print("  Invalid ALT, skipping...")
                
                alp_input = input("ALP (IU/L) - normal 30-120: ").strip()
                if alp_input:
                    try:
                        patient_data['ALP'] = float(alp_input)
                    except:
                        print("  Invalid ALP, skipping...")
                
                alb_input = input("Albumin (g/L) - normal 35-50: ").strip()
                if alb_input:
                    try:
                        patient_data['ALB'] = float(alb_input)
                    except:
                        print("  Invalid Albumin, skipping...")
                
                glo_input = input("Globulin (g/L) - normal 20-35: ").strip()
                if glo_input:
                    try:
                        patient_data['GLO'] = float(glo_input)
                    except:
                        print("  Invalid Globulin, skipping...")
                
                tp_input = input("Total Protein (g/L) - normal 60-83: ").strip()
                if tp_input:
                    try:
                        patient_data['Total Protein'] = float(tp_input)
                    except:
                        print("  Invalid Total Protein, skipping...")
                
                bili_input = input("Bilirubin (mg/dL) - normal <1.2: ").strip()
                if bili_input:
                    try:
                        patient_data['Bilirubin'] = float(bili_input)
                    except:
                        print("  Invalid Bilirubin, skipping...")
                
                print("\n SECTION 4: COMPLETE BLOOD COUNT")
                print("-" * 40)
                
                hct_input = input("HCT (%) - normal 36-48: ").strip()
                if hct_input:
                    try:
                        patient_data['HCT'] = float(hct_input)
                    except:
                        print("  Invalid HCT, skipping...")
                
                pla_input = input("Platelets (10³/L) - normal 150-450: ").strip()
                if pla_input:
                    try:
                        patient_data['PLA'] = float(pla_input)
                    except:
                        print("  Invalid Platelets, skipping...")
                
                rdw_input = input("RDW (%) - normal 11.5-14.5: ").strip()
                if rdw_input:
                    try:
                        patient_data['RDW'] = float(rdw_input)
                    except:
                        print("  Invalid RDW, skipping...")
                
                mch_input = input("MCH (pg) - normal 27-33: ").strip()
                if mch_input:
                    try:
                        patient_data['MCH'] = float(mch_input)
                    except:
                        print("  Invalid MCH, skipping...")
                
                hb_input = input("Hemoglobin (g/dL) - normal 12-16: ").strip()
                if hb_input:
                    try:
                        patient_data['HB'] = float(hb_input)
                    except:
                        print("  Invalid Hemoglobin, skipping...")
                
                print("\n SECTION 5: LIPID PROFILE")
                print("-" * 40)
                
                chol_input = input("Total Cholesterol (mg/dL) - normal <200: ").strip()
                if chol_input:
                    try:
                        patient_data['CHOL'] = float(chol_input)
                    except:
                        print("  Invalid Cholesterol, skipping...")
                
                hdl_input = input("HDL (mg/dL) - normal 40-60: ").strip()
                if hdl_input:
                    try:
                        patient_data['HDL'] = float(hdl_input)
                    except:
                        print("  Invalid HDL, skipping...")
                
                ldl_input = input("LDL (mg/dL) - normal <100: ").strip()
                if ldl_input:
                    try:
                        patient_data['LDL'] = float(ldl_input)
                    except:
                        print("  Invalid LDL, skipping...")
                
                trig_input = input("Triglycerides (mg/dL) - normal <150: ").strip()
                if trig_input:
                    try:
                        patient_data['Triglycerides'] = float(trig_input)
                    except:
                        print("  Invalid Triglycerides, skipping...")
                
                print("\n SECTION 6: RENAL FUNCTION")
                print("-" * 40)
                
                cre_input = input("Creatinine (mg/dL) - normal 0.5-1.1: ").strip()
                if cre_input:
                    try:
                        patient_data['CRE'] = float(cre_input)
                    except:
                        print("  Invalid Creatinine, skipping...")
                
                ua_input = input("Uric Acid (mg/dL) - normal 2.4-6.0: ").strip()
                if ua_input:
                    try:
                        patient_data['UA'] = float(ua_input)
                    except:
                        print("  Invalid Uric Acid, skipping...")
                
                urea_input = input("Urea (mg/dL) - normal 7-20: ").strip()
                if urea_input:
                    try:
                        patient_data['Urea'] = float(urea_input)
                    except:
                        print("  Invalid Urea, skipping...")
                
                print("\n SECTION 7: ELECTROLYTES")
                print("-" * 40)
                
                na_input = input("Sodium (mmol/L) - normal 135-145: ").strip()
                if na_input:
                    try:
                        patient_data['Sodium'] = float(na_input)
                    except:
                        print("  Invalid Sodium, skipping...")
                
                k_input = input("Potassium (mmol/L) - normal 3.5-5.1: ").strip()
                if k_input:
                    try:
                        patient_data['Potassium'] = float(k_input)
                    except:
                        print("  Invalid Potassium, skipping...")
                
                cl_input = input("Chloride (mmol/L) - normal 98-107: ").strip()
                if cl_input:
                    try:
                        patient_data['Chloride'] = float(cl_input)
                    except:
                        print("  Invalid Chloride, skipping...")
                
                ca_input = input("Calcium (mg/dL) - normal 8.5-10.2: ").strip()
                if ca_input:
                    try:
                        patient_data['Calcium'] = float(ca_input)
                    except:
                        print("  Invalid Calcium, skipping...")
                
                bicarb_input = input("Bicarbonate (mmol/L) - normal 22-29: ").strip()
                if bicarb_input:
                    try:
                        patient_data['Bicarbonate'] = float(bicarb_input)
                    except:
                        print("  Invalid Bicarbonate, skipping...")
                
                print("\n SECTION 8: METABOLIC")
                print("-" * 40)
                
                glucose_input = input("Glucose (mg/dL) - normal 70-100: ").strip()
                if glucose_input:
                    try:
                        patient_data['Glucose'] = float(glucose_input)
                    except:
                        print("  Invalid Glucose, skipping...")
                
                print("\n SECTION 9: INFECTIOUS/VIRAL MARKERS")
                print("-" * 40)
                
                hbv_input = input("HBV (reactive/non-reactive): ").strip().lower()
                if hbv_input:
                    patient_data['HBV'] = '1' if hbv_input in ['reactive', 'positive', '1', 'true'] else '0'
                
                ebv_input = input("EBV (reactive/non-reactive): ").strip().lower()
                if ebv_input:
                    patient_data['EBV'] = '1' if ebv_input in ['reactive', 'positive', '1', 'true'] else '0'
                
                fh_input = input("Family History of Cancer (yes/no): ").strip().lower()
                if fh_input:
                    patient_data['Has_Cancer_Family_History'] = '1' if fh_input in ['yes', 'y', '1', 'true'] else '0'
                
                print("\n" + "="*60)
                print("Analyzing patient data...")
                print("="*60)
                
                result = predictor.predict_risk(patient_data)
                display_results(result)
                
            elif choice == '3':
                print("\nSample Patient IDs (first 10):")
                sample_ids = list(predictor.patient_database.keys())[:10]
                for i, pid in enumerate(sample_ids, 1):
                    print(f"  {i}. {pid}")
                    
            elif choice == '4':
                print("\nExiting...")
                break
            else:
                print("Invalid option. Please enter 1, 2, 3, or 4.")
                
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")
            continue


def display_results(result):
    """Display prediction results"""
    print("\n" + "="*70)
    print("RISK ASSESSMENT RESULTS")
    print("="*70)
    
    print(f"Patient ID: {result['patient_id']}")
    print(f"Gender: {result.get('gender', 'Not specified')}")
    
    if result['risk_score'] is None:
        print(f"\nStatus: {result['risk_level']}")
        print(f"Message: {result['message']}")
    else:
        print(f"\n📊 Risk Score: {result['risk_score']}%")
        print(f"🏷️ Risk Level: {result['risk_level']}")
        
        if result['risk_score'] < 30:
            print(f"   (LOW RISK: 0-30%)")
        elif result['risk_score'] < 65:
            print(f"   (MODERATE RISK: 30-65%)")
        else:
            print(f"   (HIGH RISK: 65-100%)")
        
        if result['all_features']:
            print("\n" + "-"*70)
            print("ALL AVAILABLE FEATURES STATUS:")
            print("-"*70)
            
            high_risk = []
            moderate_risk = []
            normal = []
            
            for f in result['all_features']:
                if f['status'] == 'HIGH':
                    high_risk.append(f)
                elif f['status'] == 'MODERATE':
                    moderate_risk.append(f)
                else:
                    normal.append(f)
            
            if high_risk:
                print("\n🔴 HIGH RISK FEATURES:")
                for f in high_risk:
                    print(f"  • {f['feature']}: {f['value']}")
                    print(f"    {f['description']}")
            
            if moderate_risk:
                print("\n🟡 MODERATE RISK FEATURES:")
                for f in moderate_risk:
                    print(f"  • {f['feature']}: {f['value']}")
                    print(f"    {f['description']}")
            
            if normal:
                print("\n🟢 NORMAL FEATURES:")
                for f in normal[:10]:
                    print(f"  • {f['feature']}: {f['value']} - {f['description']}")
                if len(normal) > 10:
                    print(f"  ... and {len(normal) - 10} more normal features")
        
        print("\n" + "-"*70)
        print(f"💡 Recommendation: {result['recommendation']}")
    
    print("="*70)


def main():
    """
    Main execution function.

    Startup logic:
      1. Always load patient data from CSV (database + gender detection).
      2. Check if a saved model (.pkl) exists and is current:
           - scorer_version matches  →  load it (fast, no retraining)
           - outdated / missing      →  retrain with fixed scorer, save new model
      3. Launch interactive prediction loop.

    Whenever calculate_risk_score_from_features or feature_risk_config is
    improved, bump SCORER_VERSION by 1.  The next startup will automatically
    retrain CatBoost so the ML model stays in sync with the corrected rules.
    """
    print("Initializing Cancer Risk Prediction System...")
    print("="*60)
    print("📊 Risk Scale (0-100%):")
    print("   • LOW RISK: 0-30%")
    print("   • MODERATE RISK: 30-65%")
    print("   • HIGH RISK: 65-100%")
    print("="*60)

    predictor  = CancerRiskPredictor()
    csv_file   = "cancer_features_patientid.csv"
    model_file = "cancer_risk_model.pkl"

    # ── Step 1: load patient database ────────────────────────────────────────
    try:
        predictor.load_patient_data(csv_file)
    except FileNotFoundError:
        print(f"Error: Could not find {csv_file}")
        return
    except Exception as e:
        print(f"Error loading patient data: {e}")
        import traceback; traceback.print_exc()
        return

    # ── Step 2: load or retrain model ─────────────────────────────────────────
    need_train = True

    if os.path.exists(model_file):
        print(f"\nFound saved model: {model_file}")
        try:
            saved_version = predictor.load_model(model_file)
            if saved_version == predictor.SCORER_VERSION:
                print(f"✅ Model is current (scorer v{saved_version}) — skipping retrain.")
                need_train = False
            else:
                print(f"⚠️  Saved model was trained with scorer v{saved_version}, "
                      f"but current scorer is v{predictor.SCORER_VERSION}.")
                print("   Retraining CatBoost with corrected labels...")
        except Exception as e:
            print(f"⚠️  Could not load saved model ({e}). Retraining...")
    else:
        print("\nNo saved model found — training from scratch...")

    if need_train:
        try:
            predictor = train_with_real_data(predictor, csv_file)
            predictor.save_model(model_file)
            print(f"\n💾 Model saved to '{model_file}'  (scorer v{predictor.SCORER_VERSION})")
        except Exception as e:
            print(f"Error during training: {e}")
            import traceback; traceback.print_exc()
            return

    print(f"\nSystem ready — using ALL {len(predictor.all_features)} features for prediction.")
    interactive_prediction(predictor)


if __name__ == "__main__":
    main()
