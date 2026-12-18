import os
import joblib
import pandas as pd

MODEL_FILE = "student_performance_model.pkl"

if not os.path.exists(MODEL_FILE):
    print("Model file not found. First run: python train_model.py")
    raise SystemExit

model = joblib.load(MODEL_FILE)

print("\nSTUDENT PERFORMANCE PREDICTION")
print("--------------------------------")

try:
    study_hours = float(input("Study hours per day: "))
    attendance = float(input("Attendance percentage: "))
    previous_marks = float(input("Previous exam marks (0-100): "))
    assignment_score = float(input("Assignment score (0-100): "))
    sleep_hours = float(input("Sleep hours per day: "))

    if not (0 <= attendance <= 100 and
            0 <= previous_marks <= 100 and
            0 <= assignment_score <= 100 and
            0 <= study_hours <= 24 and
            0 <= sleep_hours <= 24):
        raise ValueError("Please enter values within the valid ranges.")

    student = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_marks": previous_marks,
        "assignment_score": assignment_score,
        "sleep_hours": sleep_hours
    }])

    result = model.predict(student)[0]
    result = max(0, min(100, result))

    print("\nPredicted Final Marks:", round(result, 2), "/ 100")

except ValueError as error:
    print("Invalid input:", error)
