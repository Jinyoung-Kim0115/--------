import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
import scipy.stats as stats


adv = pd.read_csv('Advertising1.csv')
display(adv, shape)
adv.head()

y = adv['sales']
x = adv['tv']
n = adv.shape[0]
plt.plot(x,y,'o',color='blue')

xbar = np.mean(x)
ybar = np.mean(y)
Sxx = np.sum((x-xbar)**2)
Syy = np.sum((y-ybar)**2)
Sxy = np.sum((x-xbar)*(y-ybar))

data = np.colum_stack((xbar,ybar,Sxx,Syy,Sxy))
SS = pd.DataFrame(data, columns=['xbar','ybar','Sxx','Syy','Sxy'])

pd.options.display.float_format = '{:,.1f}'.format

beta1hat = Sxy/Sxx
beta0hat = ybar - beta1hat*xbar

print(f'the equation od the rehression line:', y={beta0hat:6.4}+{beta1hat:6.3})

yhat = beta0hat + beta1hat*x
e =y - yhat

plt.scatter(x,y,color='blue')
plt.plot(x,yhat, color='red')
plt.show()

k = 1
df = n-k-1
SST = np.sum((y-ybar)**2)
SSR = np.sum((yhat-ybar)**2)
SSE = np.sum((y-yhat)**2)

data = np.column_stack((SST,SSR,SSE))
SSA = pd.DataFrame(data, columns=['SST','SSR','SSE'])

pd.options.display.float_format = '{:.1f}'.format
display(SSA)

R2 = SSR/SST
r = Sxy/np.sqrt(Sxx*Sxy)
s2 = SSE/(n-2)
s = np.sqry(s2)

data = np.column_stack((n,R2,r,s2,s))
Summary = pd.DataFrame(data, columns={'','','','',''})

pd.options.display.float_format = '{:,.2f}'.format
display(Summary)

alpha = 0.05
yhatse = s*np.sqrt(1/n+(x-xbar)**2/Sxx)
yhatLB = yhat - stats.t(df=n-2).ppf(1-alpha/2)*yhatse
yhatUB = yhat + stats.t(df=n-2).ppf(1-alpha/2)*yhatse

plt.scatter(x, y, color='blue')
plt.plot(x, yhat, color =' red')
plt.plot(x, yhatUB, color='orange')
plt.plot(x, yhatLB, color='orange')
plt.show()

X= x
X = sm.add_constant(X)
display(X)
results = sm.OLS(y,X).fit()
results.table[1]