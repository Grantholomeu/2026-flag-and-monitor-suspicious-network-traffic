import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix 

# Import the dataset, clean column names, and eliminate non-actionable rows. 
df = pd.read_csv('Tuesday-WorkingHours.pcap_ISCX.csv')
df.columns = df.columns.str.strip()
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

# Isolate the variables we need to estimate a brute force attack. 
features = ['Destination Port', 'Flow Duration', 'Flow Packets/s', 'Flow Bytes/s', 'Label']
df_profile = df[features]

# Calculate a baseline for benign traffic
benign_traffic = df_profile[df_profile['Label'] == 'BENIGN']
mean_packets_per_sec = benign_traffic['Flow Packets/s'].mean()
std_packets_per_sec = benign_traffic['Flow Packets/s'].std()

# Define what should throw a warning. 
threshold = mean_packets_per_sec + (3 * std_packets_per_sec)

# Flag potential brute force traffic hitting port 22 or 21
anomalies = df_profile[
    ((df_profile['Destination Port'] == 22) | (df_profile['Destination Port'] == 21)) & 
    (df_profile['Flow Packets/s'] > threshold)
]

print(f"Identified {len(anomalies)} strangely high-velocity sessions.")

# Making a column in df_profile which labels each row as suspicious or not suspicious numerically. 
df_profile['is_suspicious'] = 0
df_profile.loc[anomalies.index, 'is_suspicious'] = 1

# Making a new dataframe to operate on with a random forest with limited columns because all values must be floats. 
forest_df = df_profile[['Destination Port', 'Flow Duration', 'Flow Packets/s', 'Flow Bytes/s', 'is_suspicious']]

# Isolating features and target variables.  
X = forest_df.drop(columns=['is_suspicious']) 
y = forest_df['is_suspicious']

# Creating the training data and test data. 80% of the sample is used to train while 20% is used as a test. Random_state ensures reproducability. 
# Stratify ensures the percentage of suspicious vs. not suspicious stays the same. 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Using the RandomForestClassifier model to make 100 decision trees based on the training data. 
model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

# Predict on the test data. 
predictions = model.predict(X_test)

# Display a confusion matrix and classification report to see how the model did. 
print("--- Confusion Matrix ----")
print(confusion_matrix(y_test, predictions))

print("\n--- Classification Report ---")
print(classification_report(y_test, predictions))