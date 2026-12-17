import numpy as np
import pandas as pd
from src.preprocessing import parse_price, load_clean, FEATURES, PRICE_MIN, PRICE_MAX
from src.train import split
from src.predict import load_model, predict_price

def test_currency():
    result=parse_price(pd.Series(["$1,234.50","€ 60.00",None,"bad"]))
    assert result.iloc[0]==1234.5 and result.iloc[1]==60 and result.iloc[2:].isna().all()

def test_clean_data_and_split():
    data=load_clean()
    assert data.price.between(PRICE_MIN,PRICE_MAX).all()
    tr,va,te=split(data)
    assert not set(tr.index)&set(te.index)
    assert not set(tr.index)&set(va.index)
    assert not set(va.index)&set(te.index)
    assert len(tr)+len(va)+len(te)==len(data)
    assert not set(tr.listing_group)&set(te.listing_group)
    assert not set(tr.listing_group)&set(va.listing_group)
    assert not set(va.listing_group)&set(te.listing_group)
    assert set(data.city)=={"Paris","Lyon","Bordeaux","Pays Basque"}

def test_predict_new_listing():
    data=load_clean()
    bundle=load_model()
    for city in ["Paris","Lyon","Bordeaux","Pays Basque"]:
        x=data.loc[data.city==city,FEATURES].iloc[0].to_dict()
        x.update(number_of_reviews=0,review_scores_rating=np.nan)
        price=predict_price(bundle,x)
        assert np.isfinite(price) and price>0

def test_streamlit_app():
    from streamlit.testing.v1 import AppTest
    from src.preprocessing import ROOT
    app=AppTest.from_file(str(ROOT/"app/app.py"), default_timeout=30).run()
    assert not app.exception
    for city in ["Paris","Lyon","Bordeaux","Pays Basque"]:
        app.selectbox[0].set_value(city).run()
        app.button[0].click().run()
        assert not app.exception
        assert app.metric
    for page in ["Performances du modèle","Données et méthode"]:
        app.radio[0].set_value(page).run()
        assert not app.exception
