from flask import Flask, render_template, request

from model import FEATURES, performance_band, predict_student, train_model

app = Flask(__name__)
model, metrics = train_model()


def number_value(form, field, minimum, maximum):
    value = float(form[field])
    if not minimum <= value <= maximum:
        raise ValueError(f"{field.replace('_', ' ').title()} must be between {minimum} and {maximum}.")
    return value


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    band = None
    message = None
    form_data = {}

    if request.method == "POST":
        form_data = request.form.to_dict()
        try:
            student = {
                "study_hours": number_value(request.form, "study_hours", 0, 16),
                "attendance": number_value(request.form, "attendance", 0, 100),
                "previous_score": number_value(request.form, "previous_score", 0, 100),
                "assignments_completed": number_value(request.form, "assignments_completed", 0, 100),
                "sleep_hours": number_value(request.form, "sleep_hours", 0, 24),
                "extracurricular": request.form["extracurricular"],
                "parent_education": request.form["parent_education"],
                "internet_access": request.form["internet_access"],
            }
            prediction = predict_student(model, student)
            band = performance_band(prediction)
        except (KeyError, ValueError) as error:
            message = str(error) or "Please enter valid values in all fields."

    return render_template(
        "index.html",
        prediction=prediction,
        band=band,
        message=message,
        form_data=form_data,
        metrics=metrics,
        features=FEATURES,
    )


if __name__ == "__main__":
    app.run(debug=True)
