import geopandas as gpd
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import seaborn as sb
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
import seaborn as sns
import statsmodels.api as sm
import numpy as np
import geopandas as gpd
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


st.markdown(
    """
    <style>
    .custom-title {
        color: #CC5500 !important;
        font-size: 40px;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True
)
st.markdown('<h1 class="custom-title">Analiza socio-economică a Europei folosind PCA</h1>', unsafe_allow_html=True)


if "pagina_curenta" not in st.session_state:
    st.session_state.pagina_curenta = "Home"

meniu = ["Home", "Dataset", "Hartă"]
alegeri = st.sidebar.selectbox("Meniu", meniu, index=meniu.index(st.session_state.pagina_curenta))
st.session_state.pagina_curenta = alegeri


if alegeri == "Home":
    st.subheader("Descrierea Proiectului")
    st.write(
        "Acest proiect analizează relațiile dintre variabile socio-economice din 35 de țări europene, "
        "cu scopul de a identifica modele, diferențe regionale și posibile direcții de intervenție sau extindere. "
        "Toate datele sunt exprimate în procente, permițând o comparație uniformă între țări."
    )

    st.subheader("Variabilele folosite:")

    with st.expander("Persoane expuse riscului de sărăcie sau excluziune socială"):
        st.write(
            "Această variabilă indică procentajul populației care se află în una sau mai multe dintre următoarele situații: "
            "riscul de sărăcie după transferuri sociale, deprivare materială severă sau trai într-o gospodărie cu intensitate foarte redusă a muncii.")

    with st.expander("Inegalitatea distribuției veniturilor"):
        st.write(
            "Reflectă raportul dintre venitul total al celor mai bogați 20% din populație și venitul celor mai săraci 20%. "
            "Un raport mai mare sugerează o distribuție mai inegală a veniturilor.")

    with st.expander("Abandonul timpuriu al educației și formării (grupa de vârstă 18-24)"):
        st.write(
            "Indică procentul tinerilor care nu mai urmează nicio formă de educație sau formare și nu au finalizat învățământul secundar superior.")

    with st.expander("Rata de sărăcie în rândul persoanelor angajate, în funcție de timpul de lucru"):
        st.write(
            "Reflectă procentul persoanelor ocupate care se confruntă cu risc de sărăcie, în funcție de durata muncii (normă întreagă sau parțială).")

    with st.expander("Rata deprivării materiale și sociale"):
        st.write(
            "Măsoară procentul populației care nu își poate permite cel puțin 5 din cele 13 elemente considerate esențiale pentru un trai decent, "
            "inclusiv aspecte legate de alimente, încălzire, vacanțe sau bunuri durabile.")

    with st.expander("Angajați cu salarii mici"):
        st.write(
            "Reprezintă procentul lucrătorilor care câștigă mai puțin de două treimi din salariul median brut pe oră în respectiva țară.")


elif alegeri == "Dataset":
    st.subheader("Set de date")
    data_file = st.file_uploader("Incarca setul de date", type=["csv"])
    if data_file is not None:
        csv = pd.read_csv(data_file)



        st.dataframe(csv)
        df = pd.DataFrame(csv)

        numeric_cols = df.select_dtypes(include=['number']).columns
        for col in numeric_cols:
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)

        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        for col in numeric_cols:
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)

        csv.set_index(csv.columns[0], inplace=True)


        st.subheader("Tabel cu țările ca index:")
        st.table(df)

        st.subheader("📌 Media valorilor pe fiecare coloană numerică")

        for col in numeric_cols:
            media_val = df[col].mean()
            st.markdown(f"###  {col}")
            st.write(f"**Media UE:** {media_val:.2f}")

        regiuni_europene = {
            "Denmark": "țări scandinave",
            "Sweden": "țări scandinave",
            "Norway": "țări scandinave",
            "Finland": "țări scandinave",
            "Iceland": "țări scandinave",

            "Poland": "țări estice",
            "Czechia": "țări estice",
            "Slovakia": "țări estice",
            "Hungary": "țări estice",
            "Romania": "țări estice",
            "Bulgaria": "țări estice",
            "Latvia": "țări estice",
            "Lithuania": "țări estice",
            "Estonia": "țări estice",

            "Spain": "țări sudice",
            "Italy": "țări sudice",
            "Portugal": "țări sudice",
            "Greece": "țări sudice",
            "Cyprus": "țări sudice",
            "Malta": "țări sudice",
            "Türkiye": "țări sudice",

            "Germany": "țări centrale",
            "Austria": "țări centrale",
            "Switzerland": "țări centrale",
            "Slovenia": "țări centrale",
            "Croatia": "țări centrale",

            "France": "țări vestice",
            "Belgium": "țări vestice",
            "Netherlands": "țări vestice",
            "Luxembourg": "țări vestice",
            "Ireland": "țări vestice",

            "Albania": "țări sudice",
            "Bosnia and Herzegovina": "țări sudice",
            "Montenegro": "țări sudice",
            "Serbia": "țări sudice"
        }


        def agregare_pe_regiuni(df, tara_col="geo"):
            df = df.copy()
            df["Region"] = df[tara_col].map(regiuni_europene)
            df_clean = df.dropna(subset=["Region"])
            agregat = df_clean.groupby("Region").mean(numeric_only=True)
            return agregat


        rezultat_agregare = agregare_pe_regiuni(df, tara_col="geo")
        st.subheader("📌 Medii pe regiuni europene")
        st.dataframe(rezultat_agregare)

        numeric_cols = csv.select_dtypes(include=['number'])
        if not numeric_cols.empty:
            st.subheader("Line Chart:")
            st.line_chart(numeric_cols)
        else:
            st.warning("Nu există coloane numerice în setul de date.")
        st.subheader("Area Chart:")
        st.area_chart(csv)



        search_term = st.text_input("Introdu numele unei țări")

        csv = csv.reset_index()
        with st.expander("Click pentru a vedea toate țările"):
            for country in csv.iloc[:, 0].values:
                country_str = str(country)
                if search_term.lower() == country_str.lower():
                    st.markdown(f"🟢 **{country_str}**")
                else:
                    st.write(country_str)

        if st.button("Caută"):
            if search_term in csv.iloc[:, 0].values:
                st.success(f"✅ Țara '{search_term}' a fost găsită în setul de date!")
            else:
                st.error(f"❌ Țara '{search_term}' NU a fost găsită în setul de date.")



        st.subheader("Histograma")
        st.subheader("Vizualizarea distribuției pentru o variabilă numerică")


        if not numeric_cols.empty:
            variabila_selectata = st.selectbox("Selectează o variabilă pentru distribuție:", numeric_cols.columns)

            fig, ax = plt.subplots()
            ax.hist(numeric_cols[variabila_selectata].dropna(), bins=30, edgecolor='black', color='skyblue')
            ax.set_title(f'Distribuția: {variabila_selectata}')
            ax.set_xlabel(variabila_selectata)
            ax.set_ylabel('Frecvență')
            st.pyplot(fig)
        else:
            st.warning("Nu există variabile numerice pentru a genera histograme.")



        st.subheader("⚙️ Standardizarea unei variabile numerice (Standard Scaler)")

        col_to_scale = st.selectbox("Selectează coloana numerică pentru standardizare:",
                                    df.select_dtypes(include=['number']).columns)

        if col_to_scale:
            scaler = StandardScaler()
            df_scaled = df.copy()
            df_scaled[col_to_scale] = scaler.fit_transform(df_scaled[[col_to_scale]])

            st.write(f"**Valori standardizate pentru '{col_to_scale}':**")
            st.dataframe(df_scaled[[col_to_scale]].head())

            st.write(f"📌 Media după standardizare: `{df_scaled[col_to_scale].mean():.2f}`")
            st.write(f"📌 Deviația standard după standardizare: `{df_scaled[col_to_scale].std():.2f}`")

        st.subheader("⚙️ Normalizarea unei variabile numerice (MinMaxScaler)")

        numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()

        selected_column = st.selectbox("Selectează coloana numerică pentru normalizare:", numerical_cols)

        if selected_column:
            column_data = df[[selected_column]].dropna()

            scaler = MinMaxScaler()
            scaled_values = scaler.fit_transform(column_data)

            df_scaled = column_data.copy()
            df_scaled[selected_column + "_normalizat"] = scaled_values

            st.write(f"Valori normalizate pentru '{selected_column}':")
            st.dataframe(df_scaled.head())

            st.markdown(f"📌 **Valoare minimă după normalizare:** {scaled_values.min():.2f}")
            st.markdown(f"📌 **Valoare maximă după normalizare:** {scaled_values.max():.2f}")





        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()

        target_var = st.selectbox("Selectează variabila țintă (Y):", options=numeric_cols)
        feature_vars = st.multiselect("Selectează variabilele explicative (X):",
                                      options=[col for col in numeric_cols if col != target_var])

        if target_var and feature_vars:
            df_model = df[feature_vars + [target_var]].copy()
            df_model.replace([np.inf, -np.inf], np.nan, inplace=True)
            for col in df_model.columns:
                median_val = df_model[col].median()
                df_model[col] = df_model[col].fillna(median_val)

            X = df_model[feature_vars]
            y = df_model[target_var]

            X = sm.add_constant(X)

            model = sm.OLS(y, X).fit()

            st.subheader("Rezultatele regresiei multiple (statsmodels)")
            st.text(model.summary())

            coeffs = pd.DataFrame({
                'Variabilă': model.params.index,
                'Coeficient': model.params.values,
                'P-Value': model.pvalues
            })
            st.dataframe(coeffs)

            y_pred = model.predict(X)
            df_pred = pd.DataFrame({'Real': y, 'Predicție': y_pred})
            st.write("Compararea valorilor reale cu predicțiile:")
            st.dataframe(df_pred.head())


        def plot_pairplot_numeric1(df, numeric_cols):

            valid_numeric_cols = [col for col in numeric_cols if df[col].notna().sum() > 0]

            if len(valid_numeric_cols) > 1:
                sns.pairplot(df[valid_numeric_cols], diag_kind='kde')
                st.subheader("Pairplot pentru variabilele numerice")

                plt.suptitle("Pairplot pentru variabilele numerice", y=1.02)
                st.pyplot(plt)
            else:
                st.warning("Nu există suficiente variabile numerice pentru a crea un pairplot.")

        plot_pairplot_numeric1(df,numeric_cols)


        def plot_pairplot_numeric(df, numeric_cols):

            valid_numeric_cols = [col for col in numeric_cols if df[col].notna().sum() > 0]

            if len(valid_numeric_cols) > 1:
                selected_col = st.selectbox("Alege variabila pentru pairplot:", valid_numeric_cols)

                sns.pairplot(df[[selected_col]], diag_kind='kde')
                plt.suptitle(f"Pairplot pentru variabila: {selected_col}", y=1.02)
                st.pyplot(plt)
            else:
                st.warning("Nu există suficiente variabile numerice pentru a crea un pairplot.")


        plot_pairplot_numeric(df,numeric_cols)








        def plot_boxplot(df, col):
            plt.figure(figsize=(6, 4))
            sns.boxplot(x=df[col], palette='viridis')
            plt.title(f"Boxplot pentru '{col}'")
            plt.xlabel(col)
            plt.tight_layout()
            st.pyplot(plt)

        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()

        def find_outliers_iqr(df, col):
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers_df = df[
                (df[col] < lower_bound) | (df[col] > upper_bound)]
            return lower_bound, upper_bound, outliers_df

        if numeric_cols:
            st.subheader("Outlieri")
            relevant_cols = st.multiselect("Selectează coloane pentru analiza multiplelor outlieri:", numeric_cols)

            for col in relevant_cols:
                lower_bound, upper_bound, outliers_df = find_outliers_iqr(df, col)
                st.write(f"Coloana: {col}")
                st.write(f"Limita inferioară: {lower_bound:.2f}, Limita superioară: {upper_bound:.2f}")
                st.write(f"Număr de outlieri: {len(outliers_df)}")


                st.write("Outliers detectați:", outliers_df)


                plot_boxplot(df, col)
        else:
            st.warning("Nu există coloane numerice în setul de date.")


        corr_matrix = df[numeric_cols].corr()


        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", cbar=True, linewidths=0.5)
        plt.title("Matricea de corelație pentru variabilele numerice")
        plt.tight_layout()

        st.pyplot(plt)

        st.markdown("---")
        st.subheader("📊 Model de regresie liniară: Alege variabila de prezis")

        sns.set(style="whitegrid")

        df = pd.read_csv("tari.csv")

        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()

        st.subheader("🔍 Regresie Liniară pe Setul de Date cu Țări")

        target_var = st.selectbox("🎯 Alege variabila de predicție (Y):", options=numeric_cols)
        if target_var:
            X = df[numeric_cols].drop(columns=[target_var])
            y = df[target_var]

            data = pd.concat([X, y], axis=1).dropna()
            X = data.drop(columns=[target_var])
            y = data[target_var]

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            model = LinearRegression()
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)
            r2 = r2_score(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)

            st.subheader("📊 Rezultate Model")
            st.write(f"**R² score:** {r2:.4f}")
            st.write(f"**Mean Squared Error (MSE):** {mse:.2f}")

            st.subheader("📈 Coeficienții Regresiei")
            coeffs = pd.DataFrame({
                'Variabilă': X.columns,
                'Coeficient': model.coef_
            }).sort_values(by='Coeficient', key=abs, ascending=False)
            st.dataframe(coeffs)

            st.subheader("🎨 Predicții vs Valori reale")
            fig1, ax1 = plt.subplots()
            ax1.scatter(y_test, y_pred, alpha=0.7, color='dodgerblue')
            ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
            ax1.set_xlabel("Valori Reale")
            ax1.set_ylabel("Predicții")
            ax1.set_title("Predicții vs Valori Reale")
            st.pyplot(fig1)

            st.subheader("📉 Histogramă a erorilor")
            errors = y_test - y_pred
            fig2, ax2 = plt.subplots()
            sns.histplot(errors, bins=20, kde=True, ax=ax2, color="orange")
            ax2.set_title("Distribuția erorilor")
            ax2.set_xlabel("Eroare")
            st.pyplot(fig2)

        st.markdown("---")

        target = st.selectbox("Alege variabila țintă (pentru clasificare binară):", options=numeric_cols)
        features = st.multiselect("Alege variabile explicative:", [col for col in numeric_cols if col != target])

        if target and features:
            X = df[features].copy()
            y = (df[target] > df[target].median()).astype(int)

            imputer = SimpleImputer(strategy='mean')
            X_imputed = imputer.fit_transform(X)

            X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)

            model = LogisticRegression()
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)

            st.subheader("📈 Rezultate clasificare logistică")
            st.write("Acuratețe:", accuracy_score(y_test, y_pred))
            st.text(classification_report(y_test, y_pred))

        if st.button("🗺️ Afișează hartă"):
            st.session_state.pagina_curenta = "Hartă"
            st.rerun()

        st.subheader("📌 Clusterizare KMeans")

        numeric_cols_for_cluster = df.select_dtypes(include=['number']).columns.tolist()

        if len(numeric_cols_for_cluster) >= 2:
            cluster_features = st.multiselect(
                "Selectează variabile pentru clusterizare (minim 2):",
                options=numeric_cols_for_cluster,
                default=numeric_cols_for_cluster[:2]
            )

            if len(cluster_features) >= 2:
                df_cluster = df[cluster_features].dropna()

                n_clusters = st.slider("Număr clustere (K):", min_value=2, max_value=10, value=3)

                kmeans = KMeans(n_clusters=n_clusters, random_state=42)
                clusters = kmeans.fit_predict(df_cluster)

                df_cluster = df_cluster.copy()
                df_cluster['Cluster'] = clusters

                st.write(f"Clustere create (K={n_clusters}):")
                st.dataframe(df_cluster.head())

                if len(cluster_features) >= 2:
                    fig, ax = plt.subplots()
                    scatter = ax.scatter(df_cluster[cluster_features[0]], df_cluster[cluster_features[1]], c=clusters,
                                         cmap='viridis')
                    ax.set_xlabel(cluster_features[0])
                    ax.set_ylabel(cluster_features[1])
                    ax.set_title("Clusterizare KMeans")
                    legend1 = ax.legend(*scatter.legend_elements(), title="Clustere")
                    ax.add_artist(legend1)
                    st.pyplot(fig)
            else:
                st.warning("Selectează cel puțin 2 variabile pentru clusterizare.")
        else:
            st.warning("Nu există suficiente coloane numerice pentru clusterizare.")

        st.subheader("🗺️ Clasificarea Țărilor Europene pe Regiuni și Label Encoding")


        country_to_region = {
            'Austria': 'Europa Centrală', 'Belgium': 'Europa de Vest', 'Bulgaria': 'Europa de Est',
            'Croatia': 'Europa de Sud', 'Cyprus': 'Europa de Sud', 'Czechia': 'Europa Centrală',
            'Denmark': 'Europa de Nord', 'Estonia': 'Europa de Nord', 'Finland': 'Europa de Nord',
            'France': 'Europa de Vest', 'Germany': 'Europa Centrală', 'Greece': 'Europa de Sud',
            'Hungary': 'Europa Centrală', 'Ireland': 'Europa de Vest', 'Italy': 'Europa de Sud',
            'Latvia': 'Europa de Nord', 'Lithuania': 'Europa de Nord', 'Luxembourg': 'Europa de Vest',
            'Malta': 'Europa de Sud', 'Netherlands': 'Europa de Vest', 'Poland': 'Europa Centrală',
            'Portugal': 'Europa de Sud', 'Romania': 'Europa de Est', 'Slovakia': 'Europa Centrală',
            'Slovenia': 'Europa Centrală', 'Spain': 'Europa de Sud', 'Sweden': 'Europa de Nord',
            'Albania': 'Europa de Sud', 'Bosnia and Herzegovina': 'Europa de Sud', 'Montenegro': 'Europa de Sud',
            'North Macedonia': 'Europa de Sud', 'Serbia': 'Europa de Sud', 'Kosovo': 'Europa de Sud',
            'Iceland': 'Europa de Nord', 'Norway': 'Europa de Nord', 'Switzerland': 'Europa Centrală',
            'United Kingdom': 'Europa de Vest', 'Turkey': 'Europa de Sud-Est',
            'Liechtenstein': 'Europa Centrală', 'Monaco': 'Europa de Vest', 'San Marino': 'Europa de Sud',
            'Vatican City': 'Europa de Sud', 'Andorra': 'Europa de Sud',
            'Moldova': 'Europa de Est', 'Ukraine': 'Europa de Est', 'Belarus': 'Europa de Est'
        }

        if 'geo' in df.columns:
            df['Regiune_Europa'] = df['geo'].map(country_to_region).fillna('Necunoscută')

            st.write("Noua variabilă 'Regiune_Europa' a fost creată și mapată:")
            st.dataframe(df[['geo', 'Regiune_Europa']])

            st.write("Distribuția țărilor pe regiuni:")
            st.dataframe(df['Regiune_Europa'].value_counts())

            st.markdown("---")

            st.subheader("🔢 Aplicarea Label Encoding pe 'Regiune_Europa'")

            encoder = LabelEncoder()
            df['Regiune_Europa_Encoded'] = encoder.fit_transform(df['Regiune_Europa'].astype(str))

            st.write(f"Coloana 'Regiune_Europa' a fost encodată ca 'Regiune_Europa_Encoded' folosind Label Encoding.")


            st.write("Maparea completă Label Encoding (valoare originală -> valoare encodată):")
            mapping_df = pd.DataFrame(
                {'Regiune Originală': encoder.classes_, 'Valoare Encoded': encoder.transform(encoder.classes_)})
            st.dataframe(mapping_df)

            st.write("Tabel complet cu țările, regiunile și valorile encodate:")
            st.dataframe(df[['geo', 'Regiune_Europa', 'Regiune_Europa_Encoded']])
        else:
            st.warning(
                "Coloana 'geo' (numele țărilor) nu a fost găsită în setul de date. Nu se poate efectua clasificarea pe regiuni sau encodarea.")



elif alegeri == "Hartă":
    st.subheader("Harta Europei pe baza unei variabile numerice")

    data_file = st.file_uploader("Încarcă setul de date", type=["csv"])
    if data_file is not None:
        csv = pd.read_csv(data_file)
        csv.dropna(axis=1, how='all', inplace=True)
        csv.set_index(csv.columns[0], inplace=True)
        csv.reset_index(inplace=True)

        numeric_cols = csv.select_dtypes(include=['number']).columns.tolist()

        if not numeric_cols:
            st.warning("Nu există coloane numerice pentru a afișa pe hartă.")
        else:
            variabila_selectata = st.selectbox("Selectează variabila de vizualizat pe hartă:", numeric_cols)

            fig = px.choropleth(
                csv,
                locations='geo',
                locationmode='country names',
                color=variabila_selectata,
                color_continuous_scale='Reds',
                title=f"Harta Europei: {variabila_selectata}",
                labels={variabila_selectata: variabila_selectata}
            )
            fig.update_geos(fitbounds="locations", visible=False)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("📄 Încarcă un fișier CSV mai întâi din această secțiune.")


    st.subheader("Harta Europei cu GeoPandas")

    gdf = gpd.read_file("https://raw.githubusercontent.com/leakyMirror/map-of-europe/master/GeoJSON/europe.geojson")

    data = pd.read_csv("tari.csv")

    gdf = gdf.merge(data, left_on='NAME', right_on='geo')

    variabila = st.selectbox("Selectează variabila pentru hartă:", data.columns[1:])

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    gdf.plot(column=variabila, cmap='Reds', legend=True, ax=ax)
    ax.set_axis_off()
    st.pyplot(fig)
