import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth,association_rules
df=pd.read_csv("C:\\Users\\ELCOT\\Downloads\\market_basket.csv")
df.columns=df.columns.str.strip()
df=df.dropna(subset=['Items'])
transactions=df['Items'].astype(str).apply(lambda x:x.split(',')).tolist()

te=TransactionEncoder()
te_array=te.fit(transactions).transform(transactions)
df_encoded=pd.DataFrame(te_array,columns=te.columns_)
frequent_itemsets=fpgrowth(
    df_encoded,
    min_support=0.05,
    use_colnames=True
    )
rules=association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.7
    )
print(rules[['antecedents','consequents','support','confidence']])
