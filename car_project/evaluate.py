"""Section 5: five-fold CV, parameter search and held-out evaluation."""
from models import ROOT, load_data, baseline_models, metrics
from sklearn.model_selection import KFold, GridSearchCV, cross_val_score
from sklearn.inspection import permutation_importance
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    X, T, y, z = load_data()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    out = ROOT / "evaluation"
    out.mkdir(exist_ok=True)
    grids = {
        "Decision Tree": {"model__max_depth": [6, 10, 15, None], "model__min_samples_leaf": [1, 3, 5]},
        "Random Forest": {"model__max_depth": [12, None], "model__min_samples_leaf": [1, 2, 4], "model__max_features": [0.7, 1.0]}
    }
    candidates = {}
    rows = []
    for name, model in baseline_models().items():
        scores = -cross_val_score(model, X, y, cv=cv, scoring="neg_mean_absolute_error")
        model.fit(X,y)
        candidates[name] = (model, scores.mean(), scores.std(), {})
        if name in grids:
            search = GridSearchCV(model, grids[name], cv=cv, scoring="neg_mean_absolute_error", n_jobs=2)
            search.fit(X,y)
            i = search.best_index_
            candidates[name+" (tuned)"] = (search.best_estimator_, -search.best_score_, search.cv_results_["std_test_score"][i], search.best_params_)
        print(name, "CV complete", flush=True)
    winner = min(candidates,key=lambda k:candidates[k][1])
    for name,(model,mean,sd,params) in candidates.items():
        rows.append({"Model":name,"CV MAE":mean,"CV SD":sd,**metrics(z,model.predict(T)),"Parameters":str(params)})
    result = pd.DataFrame(rows)
    result.to_csv(out/"test_metrics.csv",index=False)
    print(result.to_string(index=False))
    print("Winner selected by CV:",winner)
    final = candidates[winner][0]
    pred = final.predict(T)
    importance = permutation_importance(final,T,z,scoring="neg_mean_absolute_error",n_repeats=5,random_state=42,n_jobs=2)
    imp = pd.Series(importance.importances_mean,index=T.columns).sort_values()
    imp.to_csv(out/"feature_importance.csv")
    print(imp)
    fig,ax=plt.subplots(figsize=(8,4))
    result.set_index("Model")[["MAE","RMSE"]].plot.bar(ax=ax,color=["#34769b","#dc9852"],rot=20)
    ax.set(ylabel="Error (£)",title="Model performance on unseen test data",xlabel="")
    fig.tight_layout(); fig.savefig(out/"figure_8_test_errors.png",dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    ax.scatter(z,pred,s=9,alpha=.4,color="#34769b")
    lo=min(z.min(),pred.min());hi=max(z.max(),pred.max())
    ax.plot([lo,hi],[lo,hi],"--",color="#555555")
    ax.set(xlabel="Actual price (£)",ylabel="Predicted price (£)",title=winner+" — unseen test data")
    fig.tight_layout(); fig.savefig(out/"figure_9_test_predictions.png",dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    imp.plot.barh(ax=ax,color="#34769b")
    ax.set(xlabel="Increase in MAE after permutation (£)",title="Predictor importance — "+winner)
    fig.tight_layout();fig.savefig(out/"figure_10_importance.png",dpi=200);plt.close(fig)
if __name__=="__main__":
    main()
