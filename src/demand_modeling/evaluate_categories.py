import pandas as pd
import numpy as np
import joblib
import os

MODEL_DIR = 'models/demand_model'
CATEGORIES = [
    'moveis_decoracao', 
    'informatica_acessorios', 
    'cama_mesa_banho',
    'beleza_saude', 
    'esporte_lazer'
]
SEGMENTS = ['High Value', 'Mid Value', 'Low Value']

def calculate_elasticity(p1, p2, prob1, prob2):
    if prob1 <= 1e-6 or (p2 - p1) == 0:
        return 0
    price_change_pct = (p2 - p1) / p1
    demand_change_pct = (prob2 - prob1) / prob1
    return demand_change_pct / price_change_pct

def deep_evaluate():
    all_results = []

    for cat in CATEGORIES:
        model_path = os.path.join(MODEL_DIR, f'demand_model_{cat}.pkl')
        if not os.path.exists(model_path):
            continue
        
        model = joblib.load(model_path)
        
        # Test across a price range
        prices = np.linspace(20, 500, 10)
        
        for seg in SEGMENTS:
            test_df = pd.DataFrame({
                'price': prices,
                'segment': [seg] * len(prices)
            })
            test_df['segment'] = test_df['segment'].astype('category')
            
            probs = model.predict(test_df)
            
            # Calculate elasticity between $100 and $150
            p_low, p_high = 100, 150
            df_elasticity = pd.DataFrame({
                'price': [p_low, p_high],
                'segment': [seg, seg]
            })
            df_elasticity['segment'] = df_elasticity['segment'].astype('category')
            probs_e = model.predict(df_elasticity)
            elasticity = calculate_elasticity(p_low, p_high, probs_e[0], probs_e[1])
            
            all_results.append({
                'Category': cat,
                'Segment': seg,
                'Prob@$50': probs[0],
                'Prob@$250': probs[4], # roughly $233
                'Prob@$500': probs[-1],
                'Elasticity': elasticity
            })

    summary_df = pd.DataFrame(all_results)
    
    print("\n" + "="*80)
    print(f"{'CATEGORY':<25} | {'SEGMENT':<12} | {'P@$50':<7} | {'P@$250':<7} | {'ELASTICITY':<10}")
    print("-"*80)
    
    for _, row in summary_df.iterrows():
        print(f"{row['Category']:<25} | {row['Segment']:<12} | {row['Prob@$50']:.3f} | {row['Prob@$250']:.3f} | {row['Elasticity']:.3f}")
    
    print("="*80)
    
    # Simple analytics to STDOUT for the user
    for cat in CATEGORIES:
        cat_data = summary_df[summary_df['Category'] == cat]
        print(f"\n[{cat.upper()} Analysis]")
        hv_e = cat_data[cat_data['Segment'] == 'High Value']['Elasticity'].values[0]
        lv_e = cat_data[cat_data['Segment'] == 'Low Value']['Elasticity'].values[0]
        print(f"  - Price Sensitivity Gap: High-Value ({hv_e:.2f}) vs Low-Value ({lv_e:.2f})")
        if abs(hv_e) < abs(lv_e):
            print(f"  - Insight: High-Value customers are significantly less sensitive than Low-Value.")
        else:
            print(f"  - Insight: Price sensitivity is relatively uniform across segments.")

if __name__ == "__main__":
    deep_evaluate()
