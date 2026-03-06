import streamlit as st
import pandas as pd
from src.preprocessing import preprocess_data
from src.entropy_weight import entropy_weight
from src.saw import saw_method
from src.topsis import topsis_method

st.title("Laptop Recommendation Decision Support System")
tab1, tab2 = st.tabs(["Automatic System","Manual System"])

with tab1:
    st.header("Automatic MADM Recommendation")
    file = st.file_uploader("Upload Laptop Dataset", type=["csv"])
    if file:
        identity, criteria, benefit, cost, steps = preprocess_data(file)
        st.subheader("Preprocessing Steps")
        for s in steps:

            st.write("✔",s["step"])
            st.caption(s["reason"])
        st.subheader("Criteria Used")
        st.write(criteria.columns.tolist())
        st.subheader("Benefit Criteria")
        st.write(benefit)
        st.subheader("Cost Criteria")
        st.write(cost)
        st.subheader("Entropy Weight")

        weights = entropy_weight(criteria)

        weight_df = pd.DataFrame({
            "Criteria":criteria.columns,
            "Weight":weights
        })

        st.dataframe(weight_df)
        st.subheader("SAW Formula")

        st.latex(r"R_{ij} = \frac{x_{ij}}{max(x_{ij})} \quad (benefit)")
        st.latex(r"R_{ij} = \frac{min(x_{ij})}{x_{ij}} \quad (cost)")
        st.latex(r"V_i = \sum w_j R_{ij}")
        st.subheader("TOPSIS Formula")
        st.latex(r"r_{ij} = \frac{x_{ij}}{\sqrt{\sum x_{ij}^2}}")
        st.latex(r"C_i = \frac{D_i^-}{D_i^+ + D_i^-}")
        saw_score = saw_method(criteria, weights, benefit, cost)
        topsis_score = topsis_method(criteria, weights, benefit, cost)
        result = identity.copy()

        result["SAW Score"] = saw_score
        result["TOPSIS Score"] = topsis_score
        result = result.sort_values("TOPSIS Score",ascending=False)
        st.subheader("Top 20 Recommended Laptops")
        st.dataframe(result.head(20))


# =========================
# TAB 2 : MANUAL MODE
# =========================
with tab2:

    st.header("Manual MADM System")

    file = st.file_uploader("Upload Custom Dataset", type=["csv"], key="manual")

    if file:

        df = pd.read_csv(file)

        st.subheader("Raw Dataset")

        st.dataframe(df.head())


        from src.encoding import encode_categorical

        encoded_df, encoding_steps = encode_categorical(df)

        st.subheader("Preprocessing Steps")

        for s in encoding_steps:

            st.write("✔",s["step"])
            st.caption(s["reason"])


        st.subheader("Select Criteria")

        criteria = st.multiselect(
            "Choose criteria columns",
            encoded_df.columns
        )

        criteria_df = encoded_df[criteria]


        st.subheader("Select Benefit Criteria")

        benefit = st.multiselect(
            "Benefit Criteria",
            criteria
        )

        cost = [c for c in criteria if c not in benefit]


        st.subheader("Weighting Method")

        weighting_method = st.selectbox(
            "Choose weighting",
            ["Entropy","AHP"]
        )


        if weighting_method == "Entropy":

            from src.entropy_weight import entropy_weight

            weights = entropy_weight(criteria_df)

        else:

            st.subheader("AHP Pairwise Matrix")

            size = len(criteria)

            matrix = []

            for i in range(size):

                row = []

                for j in range(size):

                    val = st.number_input(
                        f"{criteria[i]} vs {criteria[j]}",
                        min_value=1.0,
                        value=1.0,
                        key=f"{i}{j}"
                    )

                    row.append(val)

                matrix.append(row)

            import numpy as np

            matrix = np.array(matrix)

            from src.ahp import ahp_weight

            weights = ahp_weight(matrix)


        weight_df = pd.DataFrame({
            "Criteria":criteria,
            "Weight":weights
        })

        st.subheader("Criteria Weights")

        st.dataframe(weight_df)


        st.subheader("Ranking Method")

        methods = st.multiselect(
            "Select Methods",
            ["SAW","TOPSIS"]
        )


        results = df.copy()

        if "SAW" in methods:

            from src.saw import saw_method

            saw_score = saw_method(criteria_df, weights, benefit, cost)

            results["SAW"] = saw_score


        if "TOPSIS" in methods:

            from src.topsis import topsis_method

            topsis_score = topsis_method(criteria_df, weights, benefit, cost)

            results["TOPSIS"] = topsis_score


        if "SAW" in methods and "TOPSIS" in methods:

            results["Hybrid"] = (results["SAW"] + results["TOPSIS"]) / 2


        st.subheader("Top Recommendations")

        st.dataframe(
            results.sort_values(
                results.columns[-1],
                ascending=False
            ).head(20)
        )


        if "SAW" in methods and "TOPSIS" in methods:

            from src.correlation import compare_rankings

            corr = compare_rankings(
                results["SAW"],
                results["TOPSIS"]
            )

            st.subheader("Spearman Correlation")

            st.write(corr)


        from src.explain import explain_recommendation

        st.subheader("Explainable Recommendation")

        best = criteria_df.iloc[results.iloc[:, -1].idxmax()]

        explanation = explain_recommendation(best, weights)

        st.write(explanation)

        from src.rank_stability import rank_stability

        st.subheader("Rank Stability Analysis")

        if "SAW" in methods:

            stability = rank_stability(
                criteria_df,
                weights,
                benefit,
                cost,
                saw_method
            )

            st.write("Average Spearman Stability:", sum(stability)/len(stability))
        
        from src.monte_carlo import monte_carlo_simulation

        st.subheader("Monte Carlo Weight Simulation")

        prob = monte_carlo_simulation(
            criteria_df,
            benefit,
            cost,
            saw_method,
            simulations=300
        )

        mc_df = df.copy()

        mc_df["Win Probability"] = prob

        st.dataframe(
            mc_df.sort_values(
                "Win Probability",
                ascending=False
            ).head(20)
        )

        # from src.decision_map import decision_map

        # st.subheader("Interactive MADM Decision Map")

        # labels = df["Product"]

        # fig = decision_map(
        #     results["SAW"],
        #     results["TOPSIS"],
        #     labels
        # )

        # st.pyplot(fig)