# Feature Engineering

import pandas as pd

data = pd.read_csv("../data/raw/student_data.csv")

# Engagement score
data["engagement_score"] = (
    data["forum_posts"] +
    data["video_views"] +
    data["assignments_submitted"]
)

# Performance index
data["performance_index"] = (
    data["quiz_score"] * 0.4 +
    data["assignment_score"] * 0.6
)

# Activity ratio
data["activity_ratio"] = data["login_days"] / data["course_days"]

# Save processed dataset
data.to_csv("../data/processed/student_processed.csv", index=False)

print("Feature engineering completed")
