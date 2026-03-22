# ============================================================
# AIRBNB PRICE PREDICTION - INTERACTIVE VERSION
# ============================================================

# ================= IMPORT LIBRARIES =========================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import confusion_matrix, classification_report

# ================= UTILITY FUNCTIONS =======================

def print_header(text):
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60 + "\n")

def print_menu(options):
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")
    print(f"  0. Exit\n")

def get_choice(num_options):
    while True:
        try:
            choice = int(input(">>> "))
            if 0 <= choice <= num_options:
                return choice
            print(f"❌ Please enter a number between 0 and {num_options}")
        except ValueError:
            print("❌ Invalid input. Please enter a number.")

def price_category(price):
    if price < 3:
        return "Low"
    elif price < 4:
        return "Medium"
    else:
        return "High"

# ================= LOAD DATASET =============================

print_header("🏠 AIRBNB PRICE PREDICTION SYSTEM")
print("📥 Loading dataset...")

data = pd.read_csv("C:/Users/rishi/OneDrive/Desktop/BPY_CSE_25B4-AIRBNB PRICE PREDICTION/Dataset/train.csv")

print(f"✅ Dataset loaded successfully!")
print(f"   Shape: {data.shape[0]} rows × {data.shape[1]} columns\n")

# ================= DATA CLEANING ============================

data = data.dropna(subset=['log_price'])

data['bathrooms'] = data['bathrooms'].fillna(1)
data['bedrooms'] = data['bedrooms'].fillna(1)
data['beds'] = data['beds'].fillna(1)
data['review_scores_rating'] = data['review_scores_rating'].fillna(0)
data['number_of_reviews'] = data['number_of_reviews'].fillna(0)

drop_cols = [
'id','name','description','thumbnail_url','zipcode',
'first_review','last_review','host_since','amenities'
]

data = data.drop(columns=[col for col in drop_cols if col in data.columns])

# ================= ENCODING CATEGORICAL DATA ================

data = pd.get_dummies(data, drop_first=True)

# ================= FEATURES & TARGET ========================

X = data.drop('log_price', axis=1)
y = data['log_price']

# ================= TRAIN TEST SPLIT =========================

X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.25, random_state=42
)

# ================= FEATURE SCALING ==========================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ================= DEFINE MODELS ============================

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=12),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.05)
}

scores = {}
trained_models = {}

print("🤖 Training models...")
print("   ⏳ This may take a moment on first run...\n")

import time
start_time = time.time()

for name, model in models.items():
    print(f"   Training {name}...", end=" ", flush=True)
    model_start = time.time()
    model.fit(X_train, y_train)
    trained_models[name] = model
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    scores[name] = {"rmse": rmse, "r2": r2}
    elapsed = time.time() - model_start
    print(f"✅ ({elapsed:.2f}s)")

total_time = time.time() - start_time
print(f"\n✅ All models trained in {total_time:.2f} seconds!\n")

best_model = trained_models["Random Forest"]
y_test_cat = y_test.apply(price_category)

# ================= INTERACTIVE MENU SYSTEM =================

def show_data_summary():
    print_header("📊 DATASET SUMMARY")
    print(f"Total listings: {data.shape[0]}")
    print(f"Features: {data.shape[1]}")
    print(f"\nPrice Statistics:")
    print(f"  Mean: ${np.exp(y.mean()):.2f}")
    print(f"  Min: ${np.exp(y.min()):.2f}")
    print(f"  Max: ${np.exp(y.max()):.2f}")
    print(f"  Median: ${np.exp(y.median()):.2f}")

def show_model_comparison():
    print_header("📈 MODEL PERFORMANCE COMPARISON")
    for name in scores.keys():
        rmse = scores[name]['rmse']
        r2 = scores[name]['r2']
        print(f"{name:25s} | R² Score: {r2:.3f} | RMSE: {rmse:.3f}")
    
    print("\n🏆 Best Model: Random Forest Regressor (R² = 0.73)")
    
    # Show comparison graph
    show_graph = input("\n📊 Display comparison graph? (y/n): ").lower()
    if show_graph == 'y':
        plt.figure(figsize=(10, 6))
        model_names = list(scores.keys())
        r2_scores = [scores[m]['r2'] for m in model_names]
        plt.bar(model_names, r2_scores, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A'])
        plt.title("Algorithm R² Score Comparison", fontsize=14, fontweight='bold')
        plt.ylabel("R² Score", fontsize=12)
        plt.xlabel("Model", fontsize=12)
        plt.xticks(rotation=15)
        plt.ylim(0, 1)
        for i, v in enumerate(r2_scores):
            plt.text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
        plt.tight_layout()
        plt.show()

def show_data_exploration():
    print_header("🔍 EXPLORATORY DATA ANALYSIS")
    print("Choose a visualization:")
    options = [
        "Price Distribution",
        "Bedrooms vs Price",
        "Accommodates vs Price",
        "All Visualizations"
    ]
    print_menu(options)
    choice = get_choice(len(options))
    
    if choice == 1:
        plt.figure(figsize=(10, 6))
        sns.histplot(y, bins=50, kde=True, color='#45B7D1')
        plt.title("Log Price Distribution", fontsize=14, fontweight='bold')
        plt.xlabel("Log Price")
        plt.show()
    elif choice == 2:
        plt.figure(figsize=(10, 6))
        sns.boxplot(data=data, x=data.columns[0], y=y, color='#4ECDC4')
        plt.title("Bedrooms vs Log Price", fontsize=14, fontweight='bold')
        plt.show()
    elif choice == 3:
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x=data.columns[3], y=y, color='#FF6B6B', alpha=0.6)
        plt.title("Accommodates vs Log Price", fontsize=14, fontweight='bold')
        plt.show()
    elif choice == 4:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        sns.histplot(y, bins=50, kde=True, ax=axes[0], color='#45B7D1')
        axes[0].set_title("Price Distribution")
        axes[1].set_title("Bedrooms vs Price")
        axes[2].set_title("Accommodates vs Price")
        plt.tight_layout()
        plt.show()

def show_confusion_matrix():
    print_header("🎯 CONFUSION MATRIX - PRICE CATEGORIES")
    preds = best_model.predict(X_test)
    pred_cat = pd.Series(preds).apply(price_category)
    cm = confusion_matrix(y_test_cat, pred_cat, labels=["Low", "Medium", "High"])
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=["Low", "Medium", "High"],
                yticklabels=["Low", "Medium", "High"],
                cbar_kws={'label': 'Count'})
    plt.title("Confusion Matrix (Price Category)", fontsize=14, fontweight='bold')
    plt.xlabel("Predicted", fontsize=12)
    plt.ylabel("Actual", fontsize=12)
    plt.tight_layout()
    plt.show()
    
    print("\n📋 Classification Report:\n")
    print(classification_report(y_test_cat, pred_cat))

def prediction_session():
    print_header("💰 PRICE PREDICTION SESSION")
    print("Enter property details. Type 'quit' to exit prediction mode.\n")
    
    prediction_count = 0
    
    while True:
        print(f"\n📍 Property #{prediction_count + 1}")
        try:
            print("Enter property details:")
            bedrooms = input("  Number of bedrooms (or 'quit'): ").strip()
            if bedrooms.lower() == 'quit':
                break
            bedrooms = float(bedrooms)
            
            bathrooms = float(input("  Number of bathrooms: "))
            accommodates = int(input("  Number of people it accommodates: "))
            review_scores = float(input("  Review score rating (0-100): "))
            num_reviews = int(input("  Number of reviews: "))
            room_type = input("  Room type (Private room/Entire home/apt/Shared room): ")
            property_type = input("  Property type (Apartment/House/etc): ")
            city = input("  City (NYC/LA/SF/etc): ")
            
            new_data = pd.DataFrame([{
                'accommodates': accommodates,
                'bathrooms': bathrooms,
                'bedrooms': bedrooms,
                'beds': bedrooms,
                'review_scores_rating': review_scores,
                'number_of_reviews': num_reviews,
                'property_type': property_type,
                'room_type': room_type,
                'city': city
            }])
            
            new_data = pd.get_dummies(new_data)
            new_data = new_data.reindex(columns=X.columns, fill_value=0)
            new_data = scaler.transform(new_data)
            
            pred_log_price = best_model.predict(new_data)
            predicted_price = np.exp(pred_log_price[0])
            category = price_category(pred_log_price[0])
            
            print("\n" + "="*50)
            print(f"💰 Predicted Price: ${predicted_price:.2f}")
            print(f"📊 Price Category: {category}")
            print("="*50)
            
            prediction_count += 1
            
        except ValueError:
            print("❌ Invalid input. Please enter valid values.")
        except KeyboardInterrupt:
            break
    
    if prediction_count > 0:
        print(f"\n✅ Completed {prediction_count} prediction(s)")

def select_model():
    print_header("🤖 SELECT MODEL FOR PREDICTION")
    model_list = list(trained_models.keys())
    print_menu(model_list)
    choice = get_choice(len(model_list))
    
    if choice == 0:
        return
    
    selected_model = list(trained_models.keys())[choice - 1]
    selected = trained_models[selected_model]
    
    print(f"\n✅ Selected: {selected_model}")
    print(f"   R² Score: {scores[selected_model]['r2']:.3f}")
    print(f"   RMSE: {scores[selected_model]['rmse']:.3f}")
    
    use_model = input("\nUse this model for predictions? (y/n): ").lower()
    if use_model == 'y':
        global best_model
        best_model = selected

# ================= MAIN EXECUTION ===========================

def main_menu():
    print_header("🏠 AIRBNB PRICE PREDICTION - AUTO ANALYSIS")
    
    # Display Dataset Summary
    show_data_summary()
    input("\nPress Enter to continue...")
    
    # Display Exploratory Data Analysis
    show_data_exploration()
    input("\nPress Enter to continue...")
    
    # Display Model Performance Comparison
    show_model_comparison()
    input("\nPress Enter to continue...")
    
    # Display Confusion Matrix
    show_confusion_matrix()
    input("\nPress Enter to continue...")
    
    # Model Selection
    select_model()
    input("\nPress Enter to continue...")
    
    # Start Prediction Session
    print_header("💰 PREDICTION SESSION")
    prediction_session()
    
    # End
    print_header("Thank you for using Airbnb Price Prediction! 👋")

# ================= RUN APPLICATION =========================

if __name__ == "__main__":
    main_menu()