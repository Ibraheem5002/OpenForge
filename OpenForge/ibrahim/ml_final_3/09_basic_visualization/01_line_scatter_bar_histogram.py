import matplotlib.pyplot as plt
hours=[1,2,3,4,5]; marks=[35,42,50,55,63]
plt.figure(); plt.plot(hours,marks,marker='o'); plt.title('Line plot')
plt.figure(); plt.scatter(hours,marks); plt.title('Scatter plot')
plt.figure(); plt.bar(['ML','DS','AI'],[85,78,90]); plt.title('Bar chart')
plt.figure(); plt.hist(marks,bins=5); plt.title('Histogram')
plt.show()
