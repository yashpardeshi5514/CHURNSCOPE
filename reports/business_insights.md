# CHURNSCOPE — Business Insights and Recommendations

## 1. Contract Type

Contract type was the most important predictive feature, with a permutation importance score of 0.071894. Shuffling this feature reduced ROC-AUC by approximately 7.19 percentage points.

**Recommendation:** Review customers with flexible contracts and offer suitable long-term subscription options.

## 2. Customer Tenure

Customer tenure was the second most important feature, with an importance score of 0.047351. This indicates that the duration of the customer relationship provides valuable information for predicting churn.

**Recommendation:** Improve customer onboarding, regular follow-ups and loyalty programs.

## 3. Internet Service

Internet service recorded an importance score of 0.009936, making it the third most influential feature.

**Recommendation:** Monitor internet service quality, investigate customer complaints and offer suitable service plans.

## 4. Monthly Charges

Monthly charges recorded an importance score of 0.007548, indicating that billing information contributes to churn prediction.

**Recommendation:** Review subscription pricing and offer suitable plans based on customer requirements.

## 5. Online Security

Online security recorded an importance score of 0.006738, suggesting that security service information contributes to the model's predictive performance.

**Recommendation:** Educate customers about available security services and provide appropriate assistance.

## Business Application

CHURNSCOPE can help customer retention teams identify potentially at-risk customers and prioritize customer outreach. At the standard classification threshold, the model correctly identified 199 out of 374 actual churners in the testing dataset.

## Limitations

- The model missed 175 actual churners at the standard classification threshold.
- Historical telecommunications data may not represent other businesses.
- Demographic attributes may introduce bias.
- Feature importance does not establish the direction of an effect or prove causation.
- Predicted probabilities are estimates rather than guaranteed outcomes.
- Retention recommendations require human review and business validation.