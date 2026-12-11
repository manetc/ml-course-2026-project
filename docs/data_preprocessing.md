# Data Preprocessing

Data preprocessing is the act of cleaning and transforming our initial dataset into a cleaned, ordered and fully numerical dataset suitable for regression models.


### What challenges

We started by convert the date column into a date format. Then, we converted the variables into the right format by numerizing everything.
Num var

Our initial data recorded data every minute which generated 605,260 rows where consecutive observations were nearly identical, which lead to high autocorrelation and unnecessary computational overhead
We also had issues with non numeric features such as raw timestamps (`date`) and categorical weather strings (`main`, `description`) which could not be directly processed by standard scikit-learn regressors

### What choices

First of all, we checked for missing values, using `.info()` and `.isnull().sum()`, which confirmed no missing values across all 19 columns, eliminating the need for imputation
We choosed to remove the columns 'apparent_power, 'power_factor' and 'current' because they where higly correlated to our target variable. Keeping them could make the model rely too much on variables directly related to the target, resulting in unrealistically high performance.
Our data was collected every minute which made a lot of points similar therefore, we decided to separate our data per day, then per 6 hours slots which made our dataset too small, then per hour to only have 24 data points per day.

Therefore, after testing daily and 6-hour slots (which both severely reduced our dataset and made it too small), we aggregated using teh first observation of each hour.
- numeric features were aggregated using the mean
- categorical weather column were aggregated using the first observation of each hour
This process reduced our dataset from 605,260 rows to 10,184 hourly observations