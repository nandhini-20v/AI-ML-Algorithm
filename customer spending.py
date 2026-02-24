import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
df=pd.read_csv("C:\\Users\\ELCOT\\Downloads\\customer_spending.csv")
df.columns=df.columns.str.strip()
x=df[['Age','Spending']]
KMeans=KMeans(n_clusters=2,random_state=0)
df['cluster']=KMeans.fit_predict(x)
clu=df.groupby('cluster')['Spending'].mean()
highc=clu.idxmax()
df['spend_label']=df['cluster'].apply(lambda x:"High spender" if x==highc else "Low spender")
print(df[['Customer','Age','Spending','spend_label']].head())
plt.scatter(
    df[df['spend_label']=="High spender"]['Age'],
    df[df['spend_label']=="High spender"]['Spending'],
    label="High Spender"
    )
plt.scatter(
    df[df['spend_label']=="Low spender"]['Age'],
    df[df['spend_label']=="Low spender"]['Spending'],
    label="Low Spender"
    )
plt.xlabel("Age")
plt.ylabel("Spending")
plt.title("Customer segmentation")
plt.legend()
plt.show()
