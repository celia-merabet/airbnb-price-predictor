"""Produire les figures descriptives et d'évaluation."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from src.preprocessing import ROOT, load_clean, NUM
OUT=ROOT/"reports/figures"
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white","axes.facecolor":"white"})
COLORS={"Paris":"#0E766D","Lyon":"#DB8052","Bordeaux":"#5865A8","Pays Basque":"#A44670"}
def save(fig,name):
    fig.tight_layout(); fig.savefig(OUT/f"{name}.png",dpi=150,bbox_inches="tight"); plt.close(fig)
def main():
    df=load_clean()
    summary=df.groupby("city").price.agg(["count","mean","median","std","min","max"]).round(2)
    summary.to_csv(ROOT/"reports/city_summary.csv")
    df.groupby(["city","snapshot_date"]).price.agg(["count","median","mean"]).round(2).to_csv(ROOT/"reports/city_date_summary.csv")
    df.isna().sum().to_csv(ROOT/"reports/missing_values.csv",header=["missing"])
    fig,ax=plt.subplots(figsize=(8,4))
    for city,group in df.groupby("city"):
        ax.hist(group.price,bins=np.linspace(20,1000,45),density=True,alpha=.55,color=COLORS[city],label=city)
    ax.set(xlabel="Prix par nuit (€), frais inclus",ylabel="Densité",title="Distribution des prix par ville (20–1 000 €)"); ax.legend(); save(fig,"price_distribution")
    fig,ax=plt.subplots(figsize=(8,4))
    grouping=df.groupby(["room_type","city"]).price.median().unstack()
    grouping.plot.bar(ax=ax,color=[COLORS[c] for c in grouping.columns],rot=15)
    ax.set(ylabel="Prix médian (€)",xlabel="",title="Médiane par type de location"); save(fig,"room_type")
    corr=df[NUM+["price"]].corr()
    fig,ax=plt.subplots(figsize=(8,6)); mat=ax.imshow(corr,vmin=-1,vmax=1,cmap="RdBu_r")
    ax.set_xticks(range(len(corr)),corr.columns,rotation=35,ha="right"); ax.set_yticks(range(len(corr)),corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)): ax.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center",va="center",fontsize=8)
    fig.colorbar(mat,ax=ax); ax.set_title("Corrélation de Pearson (variables numériques)"); save(fig,"correlation")
    pred=pd.read_csv(ROOT/"reports/test_predictions.csv.gz")
    fig,ax=plt.subplots(figsize=(6,5))
    for city,g in pred.groupby("city"):
        ax.scatter(g.price,g.prediction,s=7,alpha=.25,label=city,color=COLORS[city])
    ax.plot([0,1000],[0,1000],"--",color="#666"); ax.set(xlabel="Prix réel (€)",ylabel="Prix prédit (€)",title="Test : prix réel vs prédit"); ax.legend(); save(fig,"actual_vs_predicted")
    fig,ax=plt.subplots(figsize=(8,4))
    comp=pd.read_csv(ROOT/"reports/model_comparison.csv").sort_values("mae",ascending=False)
    bars=ax.barh(comp.model,comp.mae,color=["#0E766D" if x==comp.mae.min() else "#9CB1B1" for x in comp.mae])
    ax.bar_label(bars,fmt="%.1f €",padding=3); ax.set(xlabel="MAE validation (€) — plus faible = meilleur",title="Comparaison des modèles"); ax.set_xlim(0,comp.mae.max()*1.25); save(fig,"model_comparison")
    print(summary)
if __name__=="__main__": main()
