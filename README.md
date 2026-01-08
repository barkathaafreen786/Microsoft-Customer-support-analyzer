# Microsoft Customer Support Ticket Classification & Priority Prediction

> **A 1-Day Data Science Project** simulating an automated ticket triage system for enterprise environments.

![Architecture](architecture.png) *Note: Add your architecture diagram here*

## 🎯 Problem Statement
Microsoft receives thousands of support tickets daily. Manually assigning **category** and **priority** delays resolution time and impacts customer satisfaction. This project uses Machine Learning (NLP) to **automate ticket classification** and **predict priority levels**, streamlining the support workflow.

## 🧱 Solution Overview
This system consists of:
1.  **Text Classification Model**: Uses TF-IDF and Logistic Regression to categorize tickets (e.g., Billing, Technical Issue).
2.  **Priority Prediction**: Identifies ticket urgency (High, Medium, Low).
3.  **Streamlit Web Interface**: A commercial-grade demo for real-time inference.

## 📊 Dataset
Used a dataset of customer support tickets containing:
-   **Text**: The body of the support ticket.
-   **Category**: Class labels (Technical, Billing, Product, Access).
-   **Priority**: Urgency labels (High, Medium, Low).

## ⚙️ Tech Stack
-   **Python 3.9+**
-   **Scikit-Learn** (Model Building)
-   **Pandas & NumPy** (Data Processing)
-   **Streamlit** (Web Application)
-   **Joblib** (Model Serialization)

## 🚀 How to Run

1.  **Clone the Repo**
    ```bash
    git clone https://github.com/yourusername/microsoft-support-ticket-ml.git
    cd microsoft-support-ticket-ml
    ```

2.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Train the Model** (Optional - pre-trained models included)
    ```bash
    python model_training.py
    ```

4.  **Run the App**
    ```bash
    streamlit run app.py
    ```

## 🧠 Business Impact
-   **Reduces Triage Time**: Automates the manual sorting process, saving hours of human effort daily.
-   **Improves SLA Compliance**: Ensures "High" priority tickets are flagged immediately.
-   **Scalable Architecture**: Can be easily deployed as an API on **Azure Functions** or integrated into **Power Automate** flows.

## 🔮 Future Improvements
-   **Azure Cognitive Services**: Integrate Language Service for sentiment analysis.
-   **Deep Learning**: Explore BERT/Transformer models for higher accuracy on complex queries.
-   **Feedback Loop**: Implement active learning to improve the model with new ticket data.

---

## 💬 Interview Talking Points
> "I built an ML system to automatically classify and prioritize customer support tickets using NLP. This reduces manual triage time and improves SLA compliance. The model accomplished **~85% accuracy**, and the design allows for easy integration into **Azure Functions**."
