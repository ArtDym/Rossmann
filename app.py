import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import date as dt_date

MODEL_DIR  = Path("model")
MODEL_PATH = MODEL_DIR / "rossman_data.joblib"
MODEL_PATH = Path(MODEL_PATH)

@st.cache_resource
def load_saved(path):
    return joblib.load(path)

def predict_input(single_input, saved_data):
    numeric_cols = saved_data['numeric_cols']
    categorical_cols = saved_data['categorical_cols']
    encoded_cols = saved_data['encoded_cols']
    input_cols = saved_data['input_cols']
    model = saved_data['model']
    scaler = saved_data['scaler']
    encoder = saved_data['encoder']

    # дефолтні значення
    default_input = {
        # числові
        'Promo2Weeks': 0,
        'Sales_Lag1': 0,
        'Sales_Lag2': 0,
        'Sales_Lag3': 0,
        'Sales_Lag7': 0,
        'Sales_Lag14': 0,
        'Sales_Lag30': 0,
        'Customers_Lag1': 0,
        'Customers_Lag7': 0,
        'SalesPerCustomer_Lag1': 0,

        # категоріальні
        'StateHoliday': '0',
        'StoreType': 'a',
        'Assortment': 'a',

        # інші
        'Store': 1,
        'DayOfWeek': 1,
        'Promo': 0,
        'SchoolHoliday': 0,
        'Promo2': 0,
        'Year': 2015,
        'Month': 1,
        'Day': 1,
        'DayOfYear': 1,
        'IsWeekend': 0,
        'IsPromoMonth': 0
    }

    # поєднуємо дефолти та введені значення
    filled = default_input.copy()
    filled.update(single_input)
    input_df = pd.DataFrame([filled])

    input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])
    input_df[encoded_cols] = encoder.transform(input_df[categorical_cols])
    X_input = input_df[input_cols]
    pred = model.predict(X_input)[0]
    return pred

# завантажити вхідні данні
saved_data = load_saved(MODEL_PATH)

# Заголовок застосунку
st.title('Передбачення продажів Rossmann')
st.markdown('Модель для передбачення продажів в магазинах Rossmann')

with st.form("Store Data"):
    st.subheader("Введіть параметри для магазину:")

    # Базові поля
    c0, c1 = st.columns(2)
    with c0:
        store = st.number_input("Ідентифікатор магазину", min_value=1, step=1, value=1)
        store_type = st.selectbox(
            "StoreType",
            options=['a','b','c','d'],
            format_func=lambda x: f"Тип {x.upper()}"
        )
    with c1:
        d = st.date_input("Дата", value=dt_date(2015, 5, 15))
        assortment = st.selectbox(
            "Рівень асортименту",
            options=['a','b','c'],
            format_func=lambda x: {
                'a': 'a - базовий (basic)',
                'b': 'b - розширений (extra)',
                'c': 'c - повний (extended)'
            }[x]
        )
       
    # Числові данні
    st.markdown("**Історичні данні продаж**")
    c2, c3, c4 = st.columns(3)
    with c2:
        sales_lag1 = st.number_input("1 день тому ", min_value=0, value=8000, step=100)
        sales_lag7  = st.number_input("7 днів тому", min_value=0, value=8100, step=100)
    with c3:
        sales_lag2 = st.number_input("2 дні тому", min_value=0, value=7500, step=100)
        sales_lag14 = st.number_input("14 днів тому", min_value=0, value=7900, step=100)
    with c4:
        sales_lag3 = st.number_input("3 дні тому", min_value=0, value=7200, step=100)
        sales_lag30 = st.number_input("30 днів тому", min_value=0, value=7700, step=100)

    st.markdown("**Історичні данні клієнтів**")
    c5, c6, c7 = st.columns(3)

    with c5:
        cust_lag1 = st.number_input("1 день тому", min_value=0, value=900, step=10)
    with c6:
        cust_lag7 = st.number_input("7 днів тому", min_value=0, value=870, step=10)
    with c7:
        spc_lag1 = st.number_input("Середній чек вчора", min_value=0.0, value=8.5, step=0.1, format="%.1f")

    st.markdown("**Свята**")
    state_holiday = st.selectbox(
        "Державне свято",
        options=['0','a','b','c'],
        format_func=lambda x: {
            '0': '0 - немає свята',
            'a': 'a - державне (public)',
            'b': 'b - Великдень (Easter)',
            'c': 'c - Різдво (Christmas)'
        }[x]
    )
    school_hol = st.checkbox("Шкільні канікули", value=False)
           
    st.markdown("**Промоакції**")
    c10, c11, c12 = st.columns(3)

    with c10:
        promo = st.checkbox("Промо сьогодні", value=False)   
    with c11:
        promo2 = st.checkbox("Довгострокова промо", value=False)
    with c12:
        is_promo_month = st.checkbox("Місяць промо", value=False)

    promo2w = st.number_input("Тижнів Promo2 активне", min_value=0, value=0, step=1)

    # --- Submit ---
    submitted = st.form_submit_button("Передбачити продажі")
    
    if submitted:
        # Календарні фічі з дати
        # Rossmann DayOfWeek: Monday=1 ... Sunday=7
        dow = d.weekday() + 1                   # 1..7
        year, month, day = d.year, d.month, d.day
        day_of_year = int(pd.Timestamp(d).dayofyear)
        is_weekend = 1 if dow in (6,7) else 0

        single_input = {
            # сирі числові
            'Promo2Weeks': promo2w,
            'Sales_Lag1': sales_lag1,
            'Sales_Lag2': sales_lag2,
            'Sales_Lag3': sales_lag3,
            'Sales_Lag7': sales_lag7,
            'Sales_Lag14': sales_lag14,
            'Sales_Lag30': sales_lag30,
            'Customers_Lag1': cust_lag1,
            'Customers_Lag7': cust_lag7,
            'SalesPerCustomer_Lag1': spc_lag1,

            # сирі категоріальні
            'StateHoliday': state_holiday,
            'StoreType': store_type,
            'Assortment': assortment,

            # календарні/інші
            'Store': store,
            'DayOfWeek': dow,
            'Promo': promo,
            'SchoolHoliday': school_hol,
            'Promo2': promo2,
            'Year': year,
            'Month': month,
            'Day': day,
            'DayOfYear': day_of_year,
            'IsWeekend': is_weekend,
            'IsPromoMonth': is_promo_month
        }

        try:
            pred = predict_input(single_input, saved_data)
            st.success(f"Прогноз продажів: **{pred:,.0f}**")
        except Exception as e:
            st.error(f"Помилка під час передбачення: {e}")
            st.code(single_input, language="json")
 
