"""Reproduce training-only exploratory analysis and report figures."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from sklearn.model_selection import train_test_split

root = Path(__file__).resolve().parent
out = root / "eda"
out.mkdir(exist_ok=True)
df = pd.read_csv(root / "audi_sample.csv")
df["model"] = df["model"].str.strip()
train, test = train_test_split(df, test_size=0.2, random_state=42)
print(train.describe())
print(train.select_dtypes("number").corr())
print(train.isna().sum())
print("Duplicates:", df.duplicated().sum())
print("Zero engine sizes:", train.engineSize.eq(0).sum())
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=200, bbox_inches="tight")
    plt.close(fig)

fig, ax = plt.subplots(figsize=(7,4))
ax.hist(train.price, bins=40, color="#34769b", edgecolor="white")
ax.set(title="Distribution of advertised Audi prices", xlabel="Advertised price (£)", ylabel="Number of listings")
ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
save(fig, "figure_1_price_distribution.png")

fig, ax = plt.subplots(figsize=(7,4))
ax.scatter(train.mileage, train.price, s=10, alpha=.28, color="#34769b")
ax.set(title="Mileage and advertised price", xlabel="Mileage (miles)", ylabel="Advertised price (£)")
for axis in (ax.xaxis, ax.yaxis): axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
save(fig, "figure_2_mileage_price.png")

fig, ax = plt.subplots(figsize=(7,4))
g = train.groupby("year").price.agg(["median","count"])
g = g[g["count"] >= 10]
ax.plot(g.index, g["median"], marker="o", color="#34769b")
ax.set(title="Median advertised price by registration year", xlabel="Registration year (at least 10 listings)", ylabel="Median price (£)")
ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
save(fig, "figure_3_year_price.png")

fig, ax = plt.subplots(figsize=(7,5))
corr = train.select_dtypes("number").corr()
img=ax.imshow(corr, cmap="RdBu_r", vmin=-1,vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=35, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        v=corr.iloc[i,j]
        ax.text(j,i,f"{v:.2f}",ha="center",va="center",color="white" if abs(v)>.65 else "black")
fig.colorbar(img,ax=ax,label="Pearson correlation")
ax.set_title("Correlation between numerical attributes")
save(fig,"figure_4_correlation.png")

fig,ax=plt.subplots(figsize=(7,4))
groups=train.groupby("transmission").price
ax.boxplot([g for _,g in groups], tick_labels=[n for n,_ in groups], patch_artist=True, boxprops={"facecolor":"#b3d3e5"})
ax.set(title="Advertised prices by transmission",xlabel="Transmission",ylabel="Advertised price (£)")
ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
save(fig,"figure_5_transmission.png")
print("Figures saved.")
