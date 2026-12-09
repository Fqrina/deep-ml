import pandas as pd


def count_by_band(df, edges, labels):
    count = [0] * len(labels)
    for _, row in df.iterrows():
        for i in range(len(labels)):
            if row["age"] < edges[i+1] and row["age"] >= edges[i]:
                count[i]+=1
                break
    return {"band": labels, "count": count}
