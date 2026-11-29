import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
df=pd.DataFrame({'Hours':[1,2,3,4,5,6,7,8],'Attendance':[55,60,65,70,75,80,85,90],'Marks':[35,40,48,55,61,70,76,85]})
plt.figure(); sns.boxplot(data=df); plt.title('Boxplot')
plt.figure(); sns.heatmap(df.corr(),annot=True); plt.title('Correlation heatmap'); plt.show()
