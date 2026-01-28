import gradio as gr
import pickle
import pandas as pd
import numpy as np

with open('best_diabetes_model.pkl', 'rb') as f:
    model = pickle.load(f)

def predict_diabetes(preg, glu, bp, skin, ins, bmi, dpf, age):
    
    input_df = pd.DataFrame([[preg, glu, bp, skin, ins, bmi, dpf, age]],
                             columns=['Pregnancies', 'Glucose', 'BloodPressure', 
                                      'SkinThickness', 'Insulin', 'BMI', 
                                      'DiabetesPedigreeFunction', 'Age'])
    
    cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    input_df[cols] = input_df[cols].replace(0, np.nan)
    
    
    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0]
    # print(prob)
    label = "Diabetic" if prediction == 1 else "Non-Diabetic"
    conf = f"{max(prob)*100:.2f}%"
    return label, conf

input=[
    gr.Slider(0,10,step=1,label="Pregnancies",value=0),
    gr.Slider(0,200,step=1,label="Glucose Level",value=0),
    gr.Slider(0,160,step=1,label="Blood Pressure",value=0),
    gr.Slider(0,100,step=1,label="Skin Thickness",value=0),
    gr.Slider(0,1000,step=1,label="Insulin Level",value=0),
    gr.Slider(0.0,1.0,step=0.1,label="BMI",value=0.0),
    gr.Slider(0.0,2.5,step=0.01,label="Diabetes Pedigree Function",value=0.0),
    gr.Slider(10,100,step=1,label="Age",value=0)
    
]
output=[
    gr.Textbox(label="Result"),
    gr.Textbox(label="Confidence")
]

demo = gr.Interface(
    fn=predict_diabetes,
    inputs=input,
    outputs=output,
    title="Diabetes Prediction App"
)

if __name__ == "__main__":
    demo.launch(share=True)