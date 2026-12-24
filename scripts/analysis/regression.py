import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import LinearRegression

# y ~ k + diversity + p + theta
#   y:         test loss of a language in a model
#   k:         number of languages in the model
#   diversity: mpd of the language group
#   p:         model size / data per language, the same for every run, so it is part of the intercept
#   theta:     how hard each language is on its own, one effect per language
df = pd.read_csv('../../results/pretrain/test_loss.csv')

# scikit-learn, coefficients only
X = pd.get_dummies(df[['k', 'mpd', 'language']], drop_first=True, dtype=float)
y = df['test_loss']
reg = LinearRegression().fit(X, y)

coefs = pd.Series(reg.coef_, index=X.columns)
coefs['intercept'] = reg.intercept_
print('sklearn R^2', round(reg.score(X, y), 3))
coefs.to_csv('../../results/pretrain/regression_sklearn.csv', header=['coef'])

# statsmodels, coefficients with standard errors and p-values
# rows from the same model share a training run, so errors are clustered by model
groups = df['model_id'].factorize()[0]
fit = smf.ols('test_loss ~ k + mpd + C(language)', data=df).fit(cov_type='cluster', cov_kwds={'groups': groups})
print(fit.summary())

result = pd.DataFrame({'coef': fit.params, 'se': fit.bse, 'p_value': fit.pvalues})
result.to_csv('../../results/pretrain/regression_statsmodels.csv')
