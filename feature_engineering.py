import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
#Load Data

file_path = "kpi.csv"   
df = pd.read_csv(file_path)
print("Initial Shape:", df.shape)
#Basic Cleaning

df.drop_duplicates(inplace=True)

#Convert event_time to datetime
df['event_time'] = pd.to_datetime(df['event_time'])

#Sort data (IMPORTANT for time features)
df = df.sort_values(['node', 'event_time'])

#Datetime Feature Engineering

df['hour'] = df['event_time'].dt.hour
df['day'] = df['event_time'].dt.day
df['day_of_week'] = df['event_time'].dt.dayofweek
df['month'] = df['event_time'].dt.month
df['is_weekend'] = df['day_of_week'].isin([5,6]).astype(int)

# Optimize Memory (Large Dataset)

for col in ['region', 'market', 'node']:
    df[col] = df[col].astype('category')

#  Encode Categorical Variables

encoder_dict = {}

for col in ['region', 'market', 'node']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoder_dict[col] = le

#  Lag Features (Previous Network State)

df['latency_lag1'] = df.groupby('node')['latency'].shift(1)
df['latency_lag2'] = df.groupby('node')['latency'].shift(2)

df['packet_loss_lag1'] = df.groupby('node')['packet_loss'].shift(1)
df['throughput_lag1'] = df.groupby('node')['throughput'].shift(1)

# Rolling Window Features

df['latency_roll_mean'] = (
    df.groupby('node')['latency']
      .rolling(window=5)
      .mean()
      .reset_index(level=0, drop=True)
)

df['throughput_roll_mean'] = (
    df.groupby('node')['throughput']
      .rolling(window=5)
      .mean()
      .reset_index(level=0, drop=True)
)

df['packet_loss_roll_mean'] = (
    df.groupby('node')['packet_loss']
      .rolling(window=5)
      .mean()
      .reset_index(level=0, drop=True)
)

# Node-Level Statistical Features

node_stats = df.groupby('node').agg({
    'latency':['mean','std'],
    'packet_loss':['mean'],
    'throughput':['mean']
})

node_stats.columns = [
    'latency_mean',
    'latency_std',
    'packet_loss_mean',
    'throughput_mean'
]

df = df.merge(node_stats, on='node', how='left')

#Interaction Features

df['latency_packet_ratio'] = df['latency'] / (df['packet_loss'] + 1)
df['throughput_latency_ratio'] = df['throughput'] / (df['latency'] + 1)

df['latency_deviation'] = df['latency'] - df['latency_mean']

# Handle Missing Values

df.bfill(inplace=True)
df.ffill(inplace=True)
df.fillna(0, inplace=True)

# Feature Scaling

scaler = StandardScaler()

numeric_cols = [
    'latency',
    'packet_loss',
    'throughput',
    'latency_roll_mean',
    'throughput_roll_mean',
    'packet_loss_roll_mean'
]

df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

#  Save Engineered Dataset

output_file = "engineered_features.csv"
df.to_csv(output_file, index=False)

print("Feature Engineering Completed")
print("Final Shape:", df.shape)
print("Saved File:", output_file)