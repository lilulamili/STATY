import streamlit as st
import pandas as pd
import numpy as np
import elements as el
import functions as fc
import modelling as ml
import os
import plotly.express as px 
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import base64

from io import BytesIO

from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, acf, pacf
#from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
#from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import matplotlib.pyplot as plt
from streamlit_js_eval import streamlit_js_eval


#----------------------------------------------------------------------------------------------
# TIME SERIES MODELLING - HELPER FUNCTIONS
#----------------------------------------------------------------------------------------------

TS_NAIVE = "Naive / seasonal naive (benchmark)"
TS_ALGS = [TS_NAIVE, "MA", "AR", "ARMA", "non-seasonal ARIMA", "seasonal ARIMA"]
TS_CODES = {TS_NAIVE: "SNAIVE", "MA": "MA", "AR": "AR", "ARMA": "ARMA", "non-seasonal ARIMA": "ARIMA", "seasonal ARIMA": "SARIMA"}
TS_TREND_KEY = {'No': 'n', 'constant term (intercept)': 'c', 'linear trend': 't', 'second order polinomial': [1, 1, 1]}
TS_IC_KEY = {'AIC': 'aic', 'BIC': 'bic', 'HQIC': 'hqic'}

#-------------------------------------
# charts (plotly)
#-------------------------------------

def ts_fig_pred(obs, pred, height=320, pred2=None, pred_name="prediction", pred2_name="one-step-ahead prediction"):
    """Observed series with predictions (dots/line) and prediction interval; optional second (one-step) prediction."""
    fig = go.Figure()
    band = pred.dropna(subset=["lower", "upper"])
    if len(band) > 0:
        fig.add_trace(go.Scatter(x=band.index, y=band["lower"], fill=None, mode='lines', line_color='rgba(255, 229, 229, 0.8)', showlegend=False))
        fig.add_trace(go.Scatter(x=band.index, y=band["upper"], fill='tonexty', mode='lines', line_color='rgba(255, 229, 229, 0.8)', name="prediction interval"))
    fig.add_trace(go.Scatter(x=obs.index, y=obs, mode='lines', line=dict(color='rgba(31, 119, 180, 1)', width=1), name="observed"))
    fig.add_trace(go.Scatter(x=pred.index, y=pred["mean"], mode='lines+markers', marker_size=4,
                             marker_color='indianred', line=dict(color='indianred', width=1), name=pred_name))
    if pred2 is not None:
        fig.add_trace(go.Scatter(x=pred2.index, y=pred2["mean"], mode='lines+markers', marker_size=4,
                                 marker_color='seagreen', line=dict(color='seagreen', width=1), name=pred2_name))
    fig.update_layout({'plot_bgcolor': 'rgba(0, 0, 0, 0)'}, showlegend=True, height=height, margin=dict(t=10, b=10),
                      legend=dict(orientation="h", y=-0.15))
    return fig


def ts_fig_overlay(obs, preds, height=320):
    """Observed series and the predictions of several models."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=obs.index, y=obs, mode='lines', name='observed', line=dict(color='rgba(31, 119, 180, 1)', width=1)))
    for name, pr in preds.items():
        fig.add_trace(go.Scatter(x=pr.index, y=pr["mean"], mode='lines+markers', name=name, marker_size=4, line=dict(width=1)))
    fig.update_layout({'plot_bgcolor': 'rgba(0, 0, 0, 0)'}, showlegend=True, height=height, margin=dict(t=10, b=10),
                      legend=dict(orientation="h", y=-0.15))
    return fig


def ts_fig_resid(resid, max_lags=40):
    """Residuals over time, residual ACF, histogram and normal QQ-plot."""
    r = resid.dropna()
    fig = make_subplots(rows=2, cols=2, subplot_titles=("Standardised residuals over time", "Residual ACF", "Histogram", "Normal QQ-plot"),
                        vertical_spacing=0.18)
    fig.add_trace(go.Scatter(x=r.index, y=r, mode='lines', line=dict(color='rgba(31, 119, 180, 1)', width=1)), row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="darkred", row=1, col=1)
    nl = max(1, min(max_lags, len(r) // 2 - 2))
    a = acf(r, nlags=nl, fft=True)
    bound = 1.96 / np.sqrt(len(r))
    fig.add_hrect(y0=-bound, y1=bound, fillcolor='rgba(198,224,180, 0.5)', line_width=0, row=1, col=2)
    fig.add_trace(go.Bar(x=list(range(1, nl + 1)), y=a[1:], width=0.25, marker_color='rgba(55, 126, 184, 0.9)',
                         hovertemplate='lag %{x}: %{y:.3f}<extra></extra>'), row=1, col=2)
    fig.update_yaxes(range=[-1.05, 1.05], row=1, col=2)
    fig.add_trace(go.Histogram(x=r, nbinsx=25, marker_color='rgba(55, 126, 184, 0.7)'), row=2, col=1)
    (osm, osr), (slope, intercept, _) = stats.probplot(r, dist="norm")
    fig.add_trace(go.Scatter(x=osm, y=osr, mode='markers', marker_size=4, marker_color='rgba(55, 126, 184, 0.9)'), row=2, col=2)
    fig.add_trace(go.Scatter(x=[osm.min(), osm.max()], y=[intercept + slope * osm.min(), intercept + slope * osm.max()],
                             mode='lines', line=dict(color='darkred', width=2)), row=2, col=2)
    fig.update_xaxes(title_text="lag", row=1, col=2)
    fig.update_xaxes(title_text="theoretical quantiles", row=2, col=2)
    fig.update_layout({'plot_bgcolor': 'rgba(0, 0, 0, 0)'}, showlegend=False, height=520, margin=dict(t=40, b=10))
    return fig


#-------------------------------------
# excel download
#-------------------------------------

def ts_excel(results):
    output = BytesIO()
    excel_file = pd.ExcelWriter(output, engine="xlsxwriter")
    results["comparison"].to_excel(excel_file, sheet_name="model_comparison")
    for name, m in results["models"].items():
        code = TS_CODES[name]
        m["info"].to_excel(excel_file, sheet_name=code + "_info")
        m["stats"].to_excel(excel_file, sheet_name=code + "_stats")
        if m["coef"] is not None:
            m["coef"].to_excel(excel_file, sheet_name=code + "_coef")
        m["tests"].to_excel(excel_file, sheet_name=code + "_tests")
        m["fitted"].to_excel(excel_file, sheet_name=code + "_fitted")
        if m.get("val") is not None:
            m["val"].to_excel(excel_file, sheet_name=code + "_validation")
            m["val1"].to_excel(excel_file, sheet_name=code + "_validation_1step")
        if m.get("fc") is not None:
            m["fc"].to_excel(excel_file, sheet_name=code + "_forecast")
    excel_file.close()
    return output.getvalue()



def app():

    # Clear cache
    #st.runtime.legacy_caching.clear_cache()

    # Hide traceback in error messages (comment out for de-bugging)
    #sys.tracebacklimit = 0

    # workaround for Firefox bug- hide the scrollbar while keeping the scrolling functionality
    st.markdown("""
        <style>
        .ReactVirtualized__Grid::-webkit-scrollbar {
        display: none;
        }

        .ReactVirtualized__Grid {
        -ms-overflow-style: none;  /* IE and Edge */
        scrollbar-width: none;  /* Firefox */
        }
        </style>
        """, unsafe_allow_html=True)
        
    #++++++++++++++++++++++++++++++++++++++++++++
    # RESET INPUT
    
    #Session state
    if 'key' not in st.session_state:
        st.session_state['key'] = 0
    reset_clicked = st.sidebar.button("Reset all your input")
    if reset_clicked:
        #st.session_state['key'] = st.session_state['key'] + 1
        streamlit_js_eval(js_expressions="parent.window.location.reload()")
    st.sidebar.markdown("")
    def in_wid_change():
        multiv_session=None 
    #++++++++++++++++++++++++++++++++++++++++++++
    # DATA IMPORT

    # File upload section
    df_dec = st.sidebar.radio("Get data", ["Use example dataset", "Upload data"])
    uploaded_data=None
    if df_dec == "Upload data":
        #st.subheader("Upload your data")
        #uploaded_data = st.sidebar.file_uploader("Make sure that dot (.) is a decimal separator!", type=["csv", "txt"])
        separator_expander=st.sidebar.expander('Upload settings')
        with separator_expander:
                      
            a4,a5=st.columns(2)
            with a4:
                dec_sep=a4.selectbox("Decimal sep.",['.',','])

            with a5:
                col_sep=a5.selectbox("Column sep.",[';',  ','  , '|', '\s+','\t','other'])
                if col_sep=='other':
                    col_sep=st.text_input('Specify your column separator')     

            a4,a5=st.columns(2)  
            with a4:    
                thousands_sep=a4.selectbox("Thousands x sep.",[None,'.', ' ','\s+', 'other'])
                if thousands_sep=='other':
                    thousands_sep=st.text_input('Specify your thousands separator')  
             
            with a5:    
                encoding_val=a5.selectbox("Encoding",[None,'utf_8','utf_8_sig','utf_16_le','cp1140','cp1250','cp1251','cp1252','cp1253','cp1254','other'])
                if encoding_val=='other':
                    encoding_val=st.text_input('Specify your encoding')  
        
        # Error handling for separator selection:
        if dec_sep==col_sep: 
            st.sidebar.error("Decimal and column separators cannot be identical!") 
        elif dec_sep==thousands_sep:
            st.sidebar.error("Decimal and thousands separators cannot be identical!") 
        elif  col_sep==thousands_sep:
            st.sidebar.error("Column and thousands separators cannot be identical!")    
        
        uploaded_data = st.sidebar.file_uploader("Default separators: decimal '.'    |     column  ';'", type=["csv", "txt"])
     
        if uploaded_data is not None:
            df = pd.read_csv(uploaded_data, decimal=dec_sep, sep = col_sep,thousands=thousands_sep,encoding=encoding_val, engine='python')
            df_name=os.path.splitext(uploaded_data.name)[0]
            st.sidebar.success('Loading data... done!')
        elif uploaded_data is None:
           df = pd.read_csv("default data/Air_passengers.csv", sep = ";|,|\t",engine='python')
           df_name='Air passangers'
    else:
        df = pd.read_csv("default data/Air_passengers.csv", sep = ";|,|\t",engine='python')
        df_name='Air passangers'
    st.sidebar.markdown("")
     
    #Basic data info
    n_rows = df.shape[0]
    n_cols = df.shape[1]  

    #------------------------------------------------------------------------------------------
    # SETTINGS

    settings_expander=st.sidebar.expander('Settings')
    with settings_expander:
        st.caption("**Precision**")
        user_precision=int(st.number_input('Number of digits after the decimal point',min_value=0,max_value=10,step=1,value=4))
        st.caption("**Help**")
        sett_hints = st.checkbox('Show learning hints', value=False)
        st.caption("**Appearance**")
        sett_wide_mode = st.checkbox('Wide mode', value=False)
        sett_theme = st.selectbox('Theme', ["Light", "Dark"])
        #sett_info = st.checkbox('Show methods info', value=False)
        #sett_prec = st.number_input('Set the number of diggits for the output', min_value=0, max_value=8, value=2)
    st.sidebar.markdown("")

    # Check if wide mode
    if sett_wide_mode:
        fc.wide_mode_func()

    # Check theme
    if sett_theme == "Dark":
        fc.theme_func_dark()
    if sett_theme == "Light":
        fc.theme_func_light()
    fc.theme_func_dl_button()

    #------------------------------------------------------------------------------------------

    #++++++++++++++++++++++++++++++++++++++++++++
    # DATA PREPROCESSING & VISUALISATION

    st.header("**Time series data**")
    st.markdown("Let STATY do the data cleaning, variable transformations, visualisations and deliver you the stats you need. Specify your data processing preferences and start exploring your data stories right below... ")

    # Check if enough data is available
    if n_cols > 0 and n_rows > 0:
        st.empty()
    else:
        st.error("ERROR: Not enough data!")
        return

    data_exploration_container = st.container()
    with data_exploration_container:
        st.header("**Data screening and processing**")
        #------------------------------------------------------------------------------------------

        #++++++++++++++++++++++
        # DATA SUMMARY

        # Main panel for data summary (pre)
        #----------------------------------

        ts_expander_raw = st.expander("Explore raw data info and stats")
        with ts_expander_raw:
            # Default data description:
            if uploaded_data == None:
                if st.checkbox("Show data description", value = False):          
                    st.markdown("**Data source:**")
                    st.markdown("The data come from Box & Jenkins (1970), but we use the version that is a companion to the book ['Time Series Analysis and Its Applications'](https://www.springer.com/de/book/9783319524511) by Shumway & Stoffer (2017).")
                                       
                    st.markdown("**Citation:**")
                    st.markdown("Box, G.E.P. and G.M. Jenkins (1970).Time Series Analysis, Forecasting, and Control. Oakland,CA: Holden-Day")
                    st.markdown("Shumway, R.H, and D.S. Stoffer (2017) Time Series Analysis and Its Applications: With R Examples. New York: Springer")
                    
                    st.markdown("**Variables in the dataset:**")

                    col1,col2=st.columns(2) 
                    col1.write("Air passengers")
                    col2.write("The monthly totals of international airline passengers")
                    
                    col1,col2=st.columns(2)
                    col1.write("Date")
                    col2.write("Month ranging from January 1949 to December 1960")
                    
                    st.markdown("")
            # Show raw data & data info
            df_summary = fc.data_summary(df) 
            if st.checkbox("Show raw time series data", value = False):      
                #st.dataframe(df.style.apply(lambda x: ["background-color: #ffe5e5" if (not pd.isna(df_summary_mq_full.loc["1%-Q"][i]) and df_summary_vt_cat[i] == "numeric" and (v <= df_summary_mq_full.loc["1%-Q"][i] or v >= df_summary_mq_full.loc["99%-Q"][i]) or pd.isna(v)) else "" for i, v in enumerate(x)], axis = 1))
                st.write(df)
                st.write("Data shape: ", n_rows,  " rows and ", n_cols, " columns")
                #st.info("** Note that NAs and numerical values below/ above the 1%/ 99% quantile are highlighted.") 
            if df[df.duplicated()].shape[0] > 0 or df.iloc[list(pd.unique(np.where(df.isnull())[0]))].shape[0] > 0:
                check_nasAnddupl=st.checkbox("Show duplicates and NAs info", value = False) 
                if check_nasAnddupl:      
                    if df[df.duplicated()].shape[0] > 0:
                        st.write("Number of duplicates: ", df[df.duplicated()].shape[0])
                        st.write("Duplicate row index: ", ', '.join(map(str,list(df.index[df.duplicated()]))))
                    if df.iloc[list(pd.unique(np.where(df.isnull())[0]))].shape[0] > 0:
                        st.write("Number of rows with NAs: ", df.iloc[list(pd.unique(np.where(df.isnull())[0]))].shape[0])
                        st.write("Rows with NAs: ", ', '.join(map(str,list(pd.unique(np.where(df.isnull())[0])))))
                
            # Show variable info 
            if st.checkbox('Show variable info', value = False): 
                #st.write(df_summary["Variable types"])
                a7, a8 = st.columns(2)
                with a7:
                    st.table(df_summary["Variable types"])
            # Show summary statistics (raw data)
            if st.checkbox('Show summary statistics (raw data)', value = False ): 
                #st.write(df_summary["ALL"])
                df_datasumstat=df_summary["ALL"]

                # Download link for summary statistics
                output = BytesIO()
                excel_file = pd.ExcelWriter(output, engine="xlsxwriter")
                df_summary["Variable types"].to_excel(excel_file, sheet_name="variable_info")
                df_summary["ALL"].to_excel(excel_file, sheet_name="summary_statistics")
                excel_file.close()
                excel_file = output.getvalue()
                b64 = base64.b64encode(excel_file)
                dl_file_name = "Summary statistics__" + df_name + ".xlsx"
                st.markdown(
                    f"""
                <a href="data:file/excel_file;base64,{b64.decode()}" id="button_dl" download="{dl_file_name}">Download summary statistics</a>
                """,
                unsafe_allow_html=True)
                st.write("")

                #dfStyler = df_datasumstat.style.set_properties(**{'text-align': 'left'}).set_table_styles([dict(selector = 'th', props=[('text-align', 'left')])]) 
                a7, a8 = st.columns(2)
                with a7:
                    st.table(df_datasumstat)
                    if fc.get_mode(df).loc["n_unique"].any():
                        st.caption("** Mode is not unique.")

        #---------------------------------
        # DATA PROCESSING       
        #---------------------------------
        (df,sb_DM_dTrans_ohe, sb_DM_dTrans_log, sb_DM_dTrans_sqrt, sb_DM_dTrans_square, sb_DM_dTrans_lag,sb_DM_dTrans_cent, sb_DM_dTrans_stand, sb_DM_dTrans_norm, sb_DM_dTrans_numCat, sb_DM_dTrans_mult, sb_DM_dTrans_div )=el.data_processing(df_name,df, n_rows,n_cols,sett_hints, user_precision,in_wid_change)
        
                 
    
    #--------------------------------------------------
    #--------------------------------------------------
    # Time-series data
    #---------------------------------------------------
    # initialisation
    st_dif_order=1
    data_predictiv_analysis_container = st.container()
    with data_predictiv_analysis_container:

        st.write("")
        st.write("")
        st.header('**Predictive data analysis and modelling**')
        st.write('Go for creating predictive models of your data using classical univariate time-series techniques! Staty will take care of the modelling for you, so you can put your focus on results interpretation and communication!')
            
        # check if dataset contains numerical data
        num_cols=df.columns  
        date_cols=df.columns
        for column in df:              
            if not df[column].dtypes in ('float', 'float64', 'int','int64','datetime64'): 
                num_cols=num_cols.drop(column) 
            elif df[column].dtypes !='datetime64':
                date_cols=date_cols.drop(column) 

        if len(num_cols)==0 or (len(num_cols)==1 and len(date_cols)==0):
            st.error("ERROR: Your dataset is not suitable for the time series analysis!")       
        else:
            a4,a5=st.columns(2)
            with a4:
                ts_var=st.selectbox('Select the variable for time-series analysis and modelling', list(num_cols))
                #ts_exo=st.selectbox('Select exogenous variables for your model', list(num_cols))
    
            with a5:
                ts_time=st.selectbox('Select the time info for your data',list(date_cols)+list(num_cols))
            
            #time series:
            ts=df[[ts_var,ts_time]]
            ts_show_ts=st.checkbox('Show time series data',value=False)

            if ts_show_ts:
                st.write(ts)
            

            # check NA's:
            n_NAs = df.iloc[list(pd.unique(np.where(ts.isnull())[0]))].shape[0]
            if n_NAs>0:
                st.error("ERROR: Your data has missing values! Find a solution for the missing values or let STATY do that for you - in the latter case, please check the menu above 'Specify your data processing preferences' (i.e., select the method that fits well your data in the 'Data imputation' section, or select 'Delete rows with NAs' in the 'Data cleaning' section)!")
            else:
                #---------------------------------
                #convert time column to datetime  
                #---------------------------------          
                try:
                    if 35<= ts[ts_time].iloc[0] <=3000:# check if the date is year only
                        ts=ts.set_index(pd.to_datetime(ts[ts_time], format='%Y')) 
                                    
                except:
                    try:
                        ts=ts.set_index(pd.to_datetime(ts[ts_time],dayfirst=True,errors='raise'))     
                        
                                    
                    except:
                        if ts_var==ts_time:
                            st.error("ERROR: Variable for time series analysis and the time info should not be the same!")
                            return
                        else:    
                            st.error("ERROR: Please change the format of the time info of your data -     \n  check 'pandas.to_datetime' requirements!")          
                            return
    
                #---------------------------------
                # Diagnosis plots and stats
                #---------------------------------
                

                st.write("")
                ts_expander_datavis = st.expander("Diagnosis plots and tests")
                with ts_expander_datavis:
                
                    st.write('**Time series pattern**')
                    
                    ts_pattern_sel=st.selectbox('Select the analysis type',['Fixed window statistics check','Simple moving window', 'Zoom in data'])
                
                    if ts_pattern_sel=='Fixed window statistics check':
                        
                        a4,a5=st.columns(2)  
                        time_list=list(ts.index) 
                        with a4: 
                            start_time=st.selectbox('Specify the window start',list(ts.index),index=0)
                        with a5:
                            end_time=st.selectbox('Specify the window end',list(ts.index),index=len(list(ts.index))-1)
                            if end_time<start_time:
                                st.error('ERROR: End time cannot be before start time!')
                                return
                        
                        #filter out time series within a given range  
                        ts_selection=np.logical_and(ts.index>=start_time ,ts.index<=end_time)
                        filtered_data = ts.loc[ts_selection]   
                        
                        filt_stats= pd.DataFrame(index = ["mean", "std", "variance"], columns = ["Window statistics"])
                        filt_stats["Window statistics"][0]=filtered_data[ts_var].mean()
                        filt_stats["Window statistics"][1]=filtered_data[ts_var].std()
                        filt_stats["Window statistics"][2]=filtered_data[ts_var].var()
                        st.table(filt_stats)

                        fig = px.area(x=ts.index, y=df[ts_var], color_discrete_sequence=['rgba(55, 126, 184, 0.7)'])
                        fig.add_trace(go.Scatter(x=filtered_data.index, y=filtered_data[ts_var], fill='tonexty',mode='lines',line_color='rgba(198,224,180, 0.6)')) # fill to trace0 y
                        fig.update_layout(showlegend=False)
                        fig.update_layout({'plot_bgcolor': 'rgba(0, 0, 0, 0)',}) 
                        fig.update_layout(yaxis=dict(title=ts_var, titlefont_size=12, tickfont_size=14,),)
                        fig.update_layout(xaxis=dict(title="", titlefont_size=12, tickfont_size=14,),)
                        
                        #fig.update_xaxes(rangeslider_visible=True)
                        st.plotly_chart(fig,use_container_width=True) 
                        
                    elif ts_pattern_sel=='Simple moving window':
                        #calculate the moving average    
                        ts_window_size=st.number_input('Specify the window size',min_value=1,max_value=len(ts))
                        ts_mw_mean=ts[ts_var].rolling(window=ts_window_size).mean()
                        ts_mw_std=ts[ts_var].rolling(window=ts_window_size).std()
                        st.write("**Moving window mean and standard deviation**")
                    # st.write('If the window has a size of 3, the moving average will start from the 3rd sample value')

                        fig = px.area(x=ts.index, y=df[ts_var], color_discrete_sequence=['rgba(55, 126, 184, 0.7)'])
                        fig.update_layout({'plot_bgcolor': 'rgba(0, 0, 0, 0)',}) 
                        fig.update_layout(yaxis=dict(title=ts_var, titlefont_size=12, tickfont_size=14,),)
                        fig.update_layout(xaxis=dict(title="", titlefont_size=12, tickfont_size=14,),)
                        fig.add_trace(go.Scatter(x=ts.index, y=ts_mw_mean, fill='tonexty',mode='lines',line_color='rgba(198,224,180, 0.6)')) # fill to trace0 y
                        fig.add_trace(go.Scatter(x=ts.index, y=ts_mw_std, fill='tozeroy',mode='lines',line_color='rgba(233,183,123, 1)')) # fill to trace0 y
                        fig.update_layout(showlegend=False)
                        
                        st.plotly_chart(fig,use_container_width=True) 
                
                    elif ts_pattern_sel=='Zoom in data':
                        st.info('You can inspect the series using a slider below the chart')
                        
                        fig = px.area(x=ts.index, y=df[ts_var], color_discrete_sequence=['rgba(55, 126, 184, 0.7)'])
                        fig.update_layout({'plot_bgcolor': 'rgba(0, 0, 0, 0)',}) 
                        fig.update_layout(yaxis=dict(title=ts_var, titlefont_size=12, tickfont_size=14,),)
                        fig.update_layout(xaxis=dict(title="", titlefont_size=12, tickfont_size=14,),)
                        
                        fig.update_xaxes(rangeslider_visible=True)
                        st.plotly_chart(fig,use_container_width=True) 



                    st.write('**Autocorrelation and partial autocorrelation plots**')
                    # diagnosis plots for raw data
                    ts_nlags = max(1, min(40, df.shape[0] // 2 - 2))  # same number of lags for ACF and PACF
                    ts_acf_vals = acf(df[ts_var], nlags=ts_nlags, fft=True)
                    ts_pacf_vals = pacf(df[ts_var], nlags=ts_nlags, method='ywm')
                    ts_conf_bound = 1.96 / np.sqrt(df.shape[0])  # approx. 95% bounds

                    fig = make_subplots(rows=1, cols=3, subplot_titles=('Time series', 'ACF', 'PACF'))
                    fig.add_trace(go.Scatter(x=ts.index, y=ts[ts_var], mode='lines', line_color='rgba(55, 126, 184, 0.7)'), row=1, col=1)
                    for ts_col, ts_vals in [(2, ts_acf_vals), (3, ts_pacf_vals)]:
                        fig.add_hrect(y0=-ts_conf_bound, y1=ts_conf_bound, fillcolor='rgba(198,224,180, 0.5)', line_width=0, row=1, col=ts_col)
                        fig.add_trace(go.Bar(x=list(range(1, ts_nlags + 1)), y=ts_vals[1:], width=0.25, marker_color='rgba(55, 126, 184, 0.9)',
                                             hovertemplate='lag %{x}: %{y:.3f}<extra></extra>'), row=1, col=ts_col)
                        fig.update_xaxes(title_text='lag', row=1, col=ts_col)
                        fig.update_yaxes(range=[-1.05, 1.05], row=1, col=ts_col)
                    fig.update_yaxes(title_text=ts_var, row=1, col=1)
                    fig.update_layout(showlegend=False, height=300, margin=dict(t=40, b=10), plot_bgcolor='rgba(0, 0, 0, 0)')
                    st.plotly_chart(fig, use_container_width=True)
                    
                    #Augmented Dickey Fuller Test (ADF Test) Ho:not stationary H1:stationary
                    st.markdown('')
                    st.write('**Augmented Dickey Fuller Test**')
                    adf_test = adfuller(ts[ts_var])
                    adf_test_table = pd.DataFrame(
                        {'ADF': [adf_test[0]], 'p-value': [adf_test[1]]},
                        index=[ts_var])
                    st.table(adf_test_table.style.format(precision=user_precision))


                    #KPSS test Ho:stationary H1:not stationary
                    st.write("")
                    st.write('**KPSS Test**')
                    st.table(ml.ts_kpss_table({ts_var: ts[ts_var]}).style.format(precision=user_precision))
                    st.caption("KPSS: H0 = stationary (the opposite of the ADF test). The p-values are interpolated from a table and lie between 0.01 and 0.10. 'trend' tests stationarity around a deterministic trend.")
                    st.markdown("")
                    
                    if sett_hints:
                        st.info(str(fc.learning_hints("ts_time_series_pattern")))
                        st.write("")
                    


            #-----------------------------------------------------------
            # Detrending and seasonal adjustment
            #-----------------------------------------------------------
            ts_expander_decomp = st.expander("Differencing, detrending and seasonal adjustment", expanded=False)
            with ts_expander_decomp:
                ts_decomp = st.selectbox("Specify your time series differencing and decomposition preferences:", 
                    ["n-order differences", "detrending", "seasonal adjustment", "detrending & seasonal adjustment"])

                #----------------------------------------------------------
                # n-order differences
                #----------------------------------------------------------
                if ts_decomp=="n-order differences":   
                                    
                    st_dif_order=st.number_input('Specify the highest differencing order',min_value=1)
                    st.write("")  

                   
                    # initialize table for the ADF test results:                      
                    adf_list=['raw series']  
                    for k in range(st_dif_order):
                        adf_list.append(str(k+1)+ '. order differences')
                    adf_test_ndiff=pd.DataFrame(index= adf_list,columns=['ADF', 'p-value'])
                    adf_test_ndiff['ADF'][0] = adfuller(ts[ts_var])[0]
                    adf_test_ndiff['p-value'][0] = adfuller(ts[ts_var])[1]

                    # n-order differences & ADF test
                    ts_difs=ts[ts_var]
                    ts_diff_list=[('raw series', ts[ts_var])]
                    for j in range(1,st_dif_order+1):
                        ts_difs=ts_difs.diff()

                        #ADF test
                        ts[adf_list[j]]=ts_difs
                        adf_test_ndiff['ADF'][j] = adfuller(ts_difs.dropna())[0]
                        adf_test_ndiff['p-value'][j] = adfuller(ts_difs.dropna())[1]
                        ts_diff_list.append((str(j) + '. order diff.', ts_difs))

                    # time series, ACF and PACF plots for the raw series and every differencing order
                    ts_nlags = max(1, min(40, (df.shape[0] - st_dif_order) // 2 - 2))  # same number of lags for all ACF and PACF plots
                    fig = make_subplots(rows=st_dif_order+1, cols=3, subplot_titles=['Time series', 'ACF', 'PACF'] + ['']*3*st_dif_order,
                                        vertical_spacing=min(0.12, 0.5/st_dif_order))
                    for j, (ts_label, ts_diff_series) in enumerate(ts_diff_list):
                        ts_row = j + 1
                        ts_diff_clean = ts_diff_series.dropna()
                        ts_conf_bound = 1.96 / np.sqrt(len(ts_diff_clean))  # approx. 95% bounds
                        fig.add_trace(go.Scatter(x=ts_diff_series.index, y=ts_diff_series, mode='lines', line_color='rgba(55, 126, 184, 0.7)'), row=ts_row, col=1)
                        fig.update_yaxes(title_text=ts_label, row=ts_row, col=1)
                        for ts_col, ts_vals in [(2, acf(ts_diff_clean, nlags=ts_nlags, fft=True)), (3, pacf(ts_diff_clean, nlags=ts_nlags, method='ywm'))]:
                            fig.add_hrect(y0=-ts_conf_bound, y1=ts_conf_bound, fillcolor='rgba(198,224,180, 0.5)', line_width=0, row=ts_row, col=ts_col)
                            fig.add_trace(go.Bar(x=list(range(1, ts_nlags + 1)), y=ts_vals[1:], width=0.25, marker_color='rgba(55, 126, 184, 0.9)',
                                                 hovertemplate='lag %{x}: %{y:.3f}<extra></extra>'), row=ts_row, col=ts_col)
                            fig.update_yaxes(range=[-1.05, 1.05], row=ts_row, col=ts_col)
                            if ts_row == st_dif_order + 1:
                                fig.update_xaxes(title_text='lag', row=ts_row, col=ts_col)
                    fig.update_layout(showlegend=False, height=220*(st_dif_order+1) + 40, margin=dict(t=40, b=10), plot_bgcolor='rgba(0, 0, 0, 0)')
                    st.plotly_chart(fig, use_container_width=True)
               
                    
                    
                    st.write("")
                    st.write('**Augmented Dickey Fuller Test**')
                    st.table(adf_test_ndiff.style.format(precision=user_precision))
                    st.write("")
                    st.write('**KPSS Test**')
                    st.table(ml.ts_kpss_table({'raw series': ts[ts_var], **{adf_list[j]: ts[adf_list[j]] for j in range(1, st_dif_order+1)}}).style.format(precision=user_precision))
                    
                    st.write("")
                    if sett_hints:
                        st.info(str(fc.learning_hints("ts_n_order_differences")))
                        st.write("")
                    
                
                    # data selection for further modelling
                    st.write("")                    
                    st_order_selection=st.selectbox('Select data for further modelling',adf_list)
                    if st_order_selection=='raw series':
                        ts_sel_data=ts[ts_var] 
                    else:       
                        ts_sel_data=ts[st_order_selection]

                    ts_show_ndifData=st.checkbox('Show selected data?', value=False)    
                    if ts_show_ndifData:
                        st.write(ts_sel_data)
                    st.markdown('')  

                #----------------------------------------------------------
                # Detrending
                #----------------------------------------------------------
                elif ts_decomp=="detrending": 
                    st.write("")
                    st.write('**Time series and the trend component**')  
                    
                    # decompose time series:
                    ts_decom_name='detrended'
                    ml.decompose_plots(ts_decomp,ts_decom_name,df,ts,ts_var,ts_time)
                    ts_detrended_show=st.checkbox('Show ACF and PACF of detrended series?', value=False)
                    if ts_detrended_show:
                        ml.series_acf_pacf_plot(ts_decom_name,ts[ts_decom_name])

                    #Augmented Dickey Fuller Test
                    st.write("")
                    st.write('**Augmented Dickey Fuller Test**')
                    
                    adf_table=ml.adf_test(ts_decom_name,ts,ts_var)
                    st.table(adf_table.style.format(precision=user_precision))
                    st.write("")
                    st.write('**KPSS Test**')
                    st.table(ml.ts_kpss_table({'raw series': ts[ts_var], ts_decom_name: ts[ts_decom_name]}).style.format(precision=user_precision))
                    
                    st.write("")
                    if sett_hints:
                        st.info(str(fc.learning_hints("ts_detrending_hints")))
                        st.write("")
    
                    # data selection for further modelling
                    st.write("")                   
                    st_order_selection=st.selectbox('Select data for further modelling',['raw series', 'detrended data'])
                    if st_order_selection=='raw series':
                        ts_sel_data=ts[ts_var] 
                    else:                     
                        ts_sel_data=ts[ts_decom_name]
                    
                    ts_show_ndifData=st.checkbox('Show selected data?', value=False)   
                    if ts_show_ndifData:
                        st.write(ts_sel_data)
                    st.markdown('')  
                    


                #----------------------------------------------------------
                # Seasonal adjustment
                #----------------------------------------------------------

                elif ts_decomp=="seasonal adjustment":
                    st.write("")
                    st.write('**Time series and the seasonal component**') 
                    # decompose time series:
                    ts_decom_name='seasonally adjusted'
                    ml.decompose_plots(ts_decomp,ts_decom_name,df,ts,ts_var,ts_time)
                    
                    ts_season_show=st.checkbox('Show ACF and PACF of seasonally adjusted series?', value=False)
                    if ts_season_show:
                        ml.series_acf_pacf_plot(ts_decom_name,ts[ts_decom_name])

                    #Augmented Dickey Fuller Test
                    st.write("")
                    st.write('**Augmented Dickey Fuller Test**')
                    adf_table=ml.adf_test(ts_decom_name,ts,ts_var)
                    st.table(adf_table.style.format(precision=user_precision))
                    st.write("")
                    st.write('**KPSS Test**')
                    st.table(ml.ts_kpss_table({'raw series': ts[ts_var], ts_decom_name: ts[ts_decom_name]}).style.format(precision=user_precision))

                    st.write("")
                    if sett_hints:
                        st.info(str(fc.learning_hints("ts_seasonal_hints")))
                        st.write("")

                    # data selection for further modelling
                    st.write("")
                    st_order_selection=st.selectbox('Select data for further modelling',['raw series', 'seasonally adjusted data'])
                    if st_order_selection=='raw series':
                        ts_sel_data=ts[ts_var] 
                    else:                     
                        ts_sel_data=ts[ts_decom_name]
 
                    ts_show_ndifData=st.checkbox('Show selected data', value=False) 
                    if ts_show_ndifData:
                        st.write(ts_sel_data)
                    st.markdown('')  
                    

                #----------------------------------------------------------
                # Detrending & seasonal adjustment
                #----------------------------------------------------------    
                elif ts_decomp=="detrending & seasonal adjustment":
                    st.write('**Time series, trend and the seasonal component**')
                # decompose time series:
                    ts_decom_name='detrended and seasonally adjusted'
                    ml.decompose_plots(ts_decomp,ts_decom_name,df,ts,ts_var,ts_time)
                    
                    ts_ds_show=st.checkbox('Show ACF and PACF of detrended and seasonally adjusted series?', value=False)
                    if ts_ds_show:
                        ml.series_acf_pacf_plot(ts_decom_name,ts[ts_decom_name])

                    #Augmented Dickey Fuller Test
                    st.write("")
                    st.write('**Augmented Dickey Fuller Test**')
                    adf_table=ml.adf_test(ts_decom_name,ts,ts_var)
                    st.table(adf_table.style.format(precision=user_precision))
                    st.write("")
                    st.write('**KPSS Test**')
                    st.table(ml.ts_kpss_table({'raw series': ts[ts_var], ts_decom_name: ts[ts_decom_name]}).style.format(precision=user_precision))

                    st.write("")
                    if sett_hints:
                        st.info(str(fc.learning_hints("ts_detrend_seasonal_hints")))
                        st.write("")

                    # data selection for further modelling
                    st.write("")
                    st.write('**Select data for further modelling:**')
                    st_order_selection=st.selectbox('',['raw series', ts_decom_name])
                    if st_order_selection=='raw series':
                        ts_sel_data=ts[ts_var] 
                    else:                     
                        ts_sel_data=ts[ts_decom_name]
                    
                    ts_show_ndifData=st.checkbox('Show selected data',  value=False) 
                    if ts_show_ndifData:
                        st.write(ts_sel_data)
                    st.markdown('')  

                


            #-----------------------------------------------------------
            # TIME SERIES MODELLING
            #-----------------------------------------------------------

            # no modelling if the data contain missing values (error message is shown above)
            if n_NAs>0:
                st.stop()

            if 'ts_results' not in st.session_state:
                st.session_state['ts_results'] = None

            def ts_show_hint(key):
                if sett_hints:
                    try:
                        ts_hint_text = fc.learning_hints(key)
                    except Exception:
                        ts_hint_text = None
                    if ts_hint_text:
                        st.info(str(ts_hint_text))
                        st.write("")

            st.write("")
            ts_expander_mod = st.expander("Specify models", expanded=False)
            with ts_expander_mod:

                ts_show_hint("ts_models_hints")

                #------------------------------------------------
                # Model selection
                #------------------------------------------------
                st.markdown("**Model selection**")
                ts_alg_sel = st.multiselect("Select modelling techniques", TS_ALGS, default=["non-seasonal ARIMA"], help="Tip: add the naive / seasonal naive benchmark - a model is only useful if it beats a trivial forecast.  If the fluctuations grow with the level of the series, a log transformation in the data processing section often helps before modelling.")
                
                # optional regressors (regression with ARMA errors)
                ts_xcols = []
                ts_x_options = [c for c in list(num_cols) if c not in (ts_var, ts_time)]
                if len(ts_x_options) > 0 and any(a != TS_NAIVE for a in ts_alg_sel):
                    ts_xcols = st.multiselect("Select regressors (optional)", ts_x_options)
                    ts_show_hint("ts_regressors_hints")

                # data used for modelling
                if len(ts_xcols) > 0:
                    ts_y_mod = ts[ts_var].copy()
                    ts_data_label = "raw series"
                    ts_reg_warning = "With regressors the raw series is modelled (the transformation selected above is not used): the regression is estimated in levels and the AR/MA part describes the remaining autocorrelation of the errors. Differencing is handled by the order d (and D) of the ARIMA models. The regression can be spurious if the errors are not stationary - check the residual tests."
                    if any(a in ("AR", "MA", "ARMA") for a in ts_alg_sel):
                        ts_reg_warning += " AR, MA and ARMA models require a stationary raw series and stationary errors."
                    st.warning(ts_reg_warning)
                else:
                    ts_y_mod = ts_sel_data.dropna()
                    ts_data_label = st_order_selection

                # differences are transformed back to the original scale
                ts_back_k = 0
                if len(ts_xcols) == 0 and ts_decomp == "n-order differences" and st_order_selection != 'raw series':
                    ts_back_k = list(adf_list).index(st_order_selection)
                    st.info("The models are estimated on the differenced series. Predictions and forecasts are transformed back to the original scale. Prediction intervals are only available for the one-step-ahead predictions on this scale.")
                elif len(ts_xcols) == 0 and st_order_selection != 'raw series':
                    st.info("The models are estimated on the '" + str(st_order_selection) + "' series, so predictions and forecasts are on this scale.")

                # detected frequency of the time stamps (default for the seasonal cycle, set in "Model parametrisation")
                ts_freq = None
                if isinstance(ts.index, pd.DatetimeIndex):
                    try:
                        ts_freq = pd.infer_freq(ts.index)
                    except Exception:
                        ts_freq = None
                ts_s = 1
                st.write("")

                

                #------------------------------------------------
                # Parametrisation
                #------------------------------------------------
                st.markdown("**Model parametrisation**", help ="The orders are selected on the training data. AR, MA and ARMA models are not differenced (d = 0) - use an ARIMA model, or difference the series above, for non-stationary data.")
                ts_parametrisation = st.checkbox('Automatic parameterization of models?', value=True)

                # seasonal cycle (only needed for the seasonal ARIMA model and the naive / seasonal naive benchmark)
                ts_seasonal_error = False
                if ("seasonal ARIMA" in ts_alg_sel) or (TS_NAIVE in ts_alg_sel):
                    ts_max_s = int(max(2, min(52, len(ts_y_mod) // 4)))
                    ts_s_default = ml.ts_default_period(ts_freq)
                    ts_presets, ts_s_opts, ts_s_index, ts_s_other = ml.ts_cycle_options(ts_s_default, ts_max_s)
                    a4, a5 = st.columns(2)
                    with a4:
                        ts_s_choice = st.selectbox("Seasonal cycle (observations per season)", ts_s_opts, index=ts_s_index)
                    if ts_s_choice == ts_s_other:
                        with a5:
                            ts_s = int(st.number_input("Number of observations per season", min_value=2, max_value=ts_max_s,
                                                       value=int(ts_s_default if 2 <= ts_s_default <= ts_max_s else 2)))
                    else:
                        ts_s = ts_presets[ts_s_choice]
                    st.caption("1 means no seasonal pattern. Look for regular peaks in the time plot or in the ACF at multiples of the cycle. The cycle can be at most a quarter of the series (and 52).")
                    ts_show_hint("ts_cycle_hints")
                    if "seasonal ARIMA" in ts_alg_sel and ts_s < 2:
                        st.error("A seasonal ARIMA model needs a seasonal cycle larger than 1 - set the cycle above or choose a non-seasonal ARIMA model.")
                        ts_seasonal_error = True
                    if TS_NAIVE in ts_alg_sel and ts_s < 2:
                        st.caption("With no seasonal cycle the benchmark is the plain naive forecast (the last value repeated).")
                    #if ts_modval and ts_s >= 2 and ts_test_steps < ts_s:
                    #    st.caption("The test window is shorter than one season.")
                    st.write("")
                ts_cfg = {"ic": "aic", "maxp": 5, "maxq": 5, "maxd": 2, "maxP": 2, "maxQ": 2, "maxD": 1}
                ts_manual = {}
                ts_has_arima = any(a in ("non-seasonal ARIMA", "seasonal ARIMA") for a in ts_alg_sel)
                ts_has_sarima = "seasonal ARIMA" in ts_alg_sel

                if ts_parametrisation:
                    if st.checkbox('Show additional settings for automatic model parametrisation?', value=False):
                        a4, a5 = st.columns(2)
                        with a4:
                            ts_cfg["ic"] = TS_IC_KEY[st.selectbox('Select the information criterion to be used for the model selection', list(TS_IC_KEY.keys()))]
                        a4, a5 = st.columns(2)
                        with a4:
                            ts_cfg["maxp"] = st.slider("Maximum order of the AR part (max p)", 1, 15, 5)
                            ts_cfg["maxq"] = st.slider("Maximum order of the MA part (max q)", 1, 15, 5)
                            if ts_has_arima:
                                ts_cfg["maxd"] = st.slider("Maximum degree of differencing (max d)", 0, 3, 2)
                        if ts_has_sarima:
                            with a5:
                                ts_cfg["maxP"] = st.slider("Maximum AR order of the seasonal component (max P)", 0, 5, 2)
                                ts_cfg["maxD"] = st.slider("Maximum seasonal differencing order (max D)", 0, 2, 1)
                                ts_cfg["maxQ"] = st.slider("Maximum MA order of the seasonal component (max Q)", 0, 5, 2)
                    
                else:
                    for ts_a in ts_alg_sel:
                        if ts_a == TS_NAIVE:
                            ts_manual[ts_a] = {"s": max(ts_s, 1)}
                            continue
                        ts_code = TS_CODES[ts_a]
                        st.markdown("*" + ts_a + "*")
                        p, d, q, pp, dd, qq = 0, 0, 0, 0, 0, 0
                        a4, a5 = st.columns(2)
                        with a4:
                            if ts_a in ("AR", "ARMA", "non-seasonal ARIMA", "seasonal ARIMA"):
                                p = st.slider("Select order of the AR part (p)", 1 if ts_a == "AR" else 0, 30 if ts_a == "AR" else 15, 2 if ts_a != "seasonal ARIMA" else 1, key="ts_p_" + ts_code)
                            if ts_a in ("non-seasonal ARIMA", "seasonal ARIMA"):
                                d = st.slider("Select the degree of differencing (d)", 0, 3, 1, key="ts_d_" + ts_code)
                            if ts_a in ("MA", "ARMA", "non-seasonal ARIMA", "seasonal ARIMA"):
                                q = st.slider("Select the order of the MA part (q)", 1 if ts_a == "MA" else 0, 15, 2 if ts_a != "seasonal ARIMA" else 1, key="ts_q_" + ts_code)
                        if ts_a == "seasonal ARIMA":
                            with a5:
                                pp = st.slider("Select the AR order of the seasonal component (P)", 0, 5, 1, key="ts_P_" + ts_code)
                                dd = st.slider("Select the seasonal differencing order (D)", 0, 2, 1, key="ts_D_" + ts_code)
                                qq = st.slider("Select the MA order of the seasonal component (Q)", 0, 5, 1, key="ts_Q_" + ts_code)
                        if d + dd == 0:
                            a4, a5 = st.columns(2)
                            with a4:
                                ts_trend_spec = st.selectbox('Include a trend component in the model specification', list(TS_TREND_KEY.keys()), index=1, key="ts_trend_" + ts_code)
                        else:
                            ts_trend_spec = 'No'
                            st.caption("Differenced models have no trend term.")
                        ts_manual[ts_a] = {"order": (p, d, q),
                                           "seasonal_order": (pp, dd, qq, ts_s) if (ts_a == "seasonal ARIMA" and ts_s >= 2) else (0, 0, 0, 0),
                                           "trend": TS_TREND_KEY[ts_trend_spec]}
                        st.write("")

                #------------------------------------------------
                # Validation and forecast
                #------------------------------------------------
                st.markdown("**Validation and forecast**")
                ts_modval = st.checkbox("Use model validation?", value=False)
                if TS_NAIVE in ts_alg_sel and not ts_modval:
                    st.info("The benchmark has no AIC or BIC and can only be compared with the other models on test data - switch on model validation.")
                ts_test_steps = 0
                if ts_modval:
                    ts_max_test = int(min(len(ts_y_mod) // 10, 30))
                    a4, a5 = st.columns(2)
                    with a4:
                        if ts_max_test >= 2:
                            ts_test_steps = int(st.slider("Select the number of test steps", 1, ts_max_test, ts_max_test))
                        else:
                            ts_test_steps = 1
                            st.write("Number of test steps: 1 (short series)")
                    st.caption("The models are estimated on the first " + str(len(ts_y_mod) - ts_test_steps) + " observations; the last " + str(ts_test_steps) + " are the test data. They are predicted (a) several steps ahead from the end of the training data and (b) one step ahead with the estimated parameters. The forecast starts at the end of the data; the model orders are kept and the coefficients are re-estimated on all observations.")

                ts_forecast = st.checkbox("Use model for forecast?", value=False)
                ts_forecast_no, ts_future_file = 1, None
                if ts_forecast:
                    a4, a5 = st.columns(2)
                    with a4:
                        ts_forecast_no = int(st.number_input('Specify the number of forecast steps', min_value=1, value=int(max(2, min(ml.ts_default_period(ts_freq), 24)))))
                    if len(ts_xcols) > 0:
                        ts_future_file = st.file_uploader("Upload the future values of your regressors (columns: " + ", ".join(ts_xcols) + "; at least " + str(ts_forecast_no) + " rows, separators are detected automatically)", type=["csv", "txt"])

                ts_level = 95  # fixed 95% prediction interval
                
                # note on the test window (needs the validation settings and the seasonal cycle, so it comes after both)
                if ts_modval and ts_s >= 2 and ts_test_steps < ts_s:
                    st.caption("The test window (" + str(ts_test_steps) + " steps) is shorter than one season (" + str(ts_s) + " observations).")



                #------------------------------------------------
                # Settings summary
                #------------------------------------------------
                st.write("")
                st.markdown("**Settings and data used in the modelling**")
                if st.checkbox("Show model settings", value=False):
                    st.markdown("**Model settings summary**")
                    st.write("- Time series: ", ts_var, " (time info: ", ts_time, ")")
                    st.write("- Data used for modelling: ", ts_data_label, " (", len(ts_y_mod), " observations)")
                    st.write("- Models: ", ", ".join(ts_alg_sel) if len(ts_alg_sel) > 0 else "none selected")
                    if len(ts_xcols) > 0:
                        st.write("- Regressors: ", ", ".join(ts_xcols))
                    if ts_s >= 2:
                        st.write("- Seasonal cycle: ", ts_s)
                    if ts_modval:
                        st.write("- Training data: ", len(ts_y_mod) - ts_test_steps, " observations, test data: ", ts_test_steps, " steps")
                    if ts_forecast:
                        st.write("- Forecast steps: ", ts_forecast_no)
                    st.write("- Prediction interval: ", ts_level, "%")
                    st.write("- Parametrisation: ", "automatic (" + [k for k, v in TS_IC_KEY.items() if v == ts_cfg["ic"]][0] + ")" if ts_parametrisation else "manual")
                st.write("")

                # signature of all modelling settings (used to remove outdated results)
                ts_sig = (ts_var, ts_time, ts_data_label, ts_back_k, tuple(ts_xcols),
                          (len(ts_y_mod), float(ts_y_mod.iloc[0]), float(ts_y_mod.iloc[-1])),
                          tuple(ts_alg_sel), ts_s, ts_modval, ts_test_steps if ts_modval else None,
                          ts_forecast, ts_forecast_no if ts_forecast else None,
                          (ts_future_file.name, ts_future_file.size) if ts_future_file is not None else None,
                          ts_parametrisation,
                          tuple(sorted(ts_cfg.items())) if ts_parametrisation else repr(sorted(ts_manual.items(), key=lambda kv: kv[0])))

                #------------------------------------------------
                # Run models
                #------------------------------------------------
                run_ts_model = st.button("Estimate time series models")
                st.write("")

                if run_ts_model:

                    ts_run_ok = True
                    ts_X, ts_X_future = None, None

                    if len(ts_alg_sel) == 0:
                        st.error("ERROR: Please select at least one modelling technique!")
                        ts_run_ok = False
                    elif ts_seasonal_error:
                        st.error("ERROR: A seasonal ARIMA model needs a seasonal cycle larger than 1!")
                        ts_run_ok = False
                    elif len(ts_y_mod) < 20 or (ts_modval and len(ts_y_mod) - ts_test_steps < 15):
                        st.error("ERROR: Not enough observations for the selected settings!")
                        ts_run_ok = False

                    # regressors
                    if ts_run_ok and len(ts_xcols) > 0:
                        ts_X = df[ts_xcols].reset_index(drop=True)
                        ts_X.index = ts_y_mod.index
                        if ts_X.isnull().any().any():
                            st.error("ERROR: The regressors contain missing values!")
                            ts_run_ok = False
                        elif ts_forecast and any(a != TS_NAIVE for a in ts_alg_sel):
                            if ts_future_file is None:
                                st.error("ERROR: Please upload the future values of the regressors or switch off the forecast!")
                                ts_run_ok = False
                            else:
                                try:
                                    ts_X_future = pd.read_csv(ts_future_file, sep=None, engine='python')[ts_xcols].apply(pd.to_numeric).iloc[:ts_forecast_no]
                                    if len(ts_X_future) < ts_forecast_no or ts_X_future.isnull().any().any():
                                        raise ValueError("incomplete")
                                    ts_X_future = ts_X_future.reset_index(drop=True)
                                except Exception:
                                    st.error("ERROR: The file with the future values could not be read, has missing values or does not contain " + str(ts_forecast_no) + " rows with the columns " + ", ".join(ts_xcols) + "!")
                                    ts_run_ok = False

                    if ts_run_ok:
                        ts_ctx = {"y": ts_y_mod, "X": ts_X, "X_future": ts_X_future, "names": [a for a in TS_ALGS if a in ts_alg_sel],
                                  "s": ts_s, "auto": ts_parametrisation, "cfg": ts_cfg, "manual": ts_manual,
                                  "do_val": ts_modval, "n_test": ts_test_steps, "do_fc": ts_forecast, "h": ts_forecast_no,
                                  "alpha": 1 - ts_level / 100, "back_k": ts_back_k, "raw_values": ts[ts_var].values.astype(float),
                                  "data_label": ts_data_label, "xcols": ts_xcols}
                        ts_bar = st.progress(0.0)
                        with st.spinner("Estimating models..."):
                            ts_new_results = ml.ts_run(ts_ctx, ts_bar)

                        if len(ts_new_results["models"]) == 0:
                            st.error("ERROR: None of the models could be estimated - " + "; ".join(k + ": " + v for k, v in ts_new_results["errors"].items()))
                        else:
                            for k, v in ts_new_results["errors"].items():
                                st.warning(k + " could not be estimated and was skipped (" + v + ")")

                            # model comparison table
                            ts_comp = {}
                            for ts_nm, ts_mm in ts_new_results["models"].items():
                                ts_row = {"Specification": ts_mm["spec_text"], "Parameters": ts_mm["Parameters"], "AIC": ts_mm["AIC"], "BIC": ts_mm["BIC"]}
                                if ts_mm.get("val_metrics") is not None:
                                    for ts_lab, ts_key in (("multi-step", "val_metrics"), ("1-step", "val_metrics_1")):
                                        ts_row["Test RMSE (" + ts_lab + ")"] = ts_mm[ts_key]["RMSE"]
                                        ts_row["Test MASE (" + ts_lab + ")"] = ts_mm[ts_key]["MASE"]
                                ts_comp[ts_nm] = ts_row
                            ts_new_results["comparison"] = pd.DataFrame.from_dict(ts_comp, orient="index")
                            ts_new_results["meta"] = {"sig": ts_sig, "ts_var": ts_var, "ts_time": ts_time,
                                                      "df_name": df_name, "do_val": ts_modval, "do_fc": ts_forecast, "h": ts_forecast_no,
                                                      "data_label": ts_data_label, "back_k": ts_back_k, "level": ts_level, "xcols": ts_xcols,
                                                      "obs": ts[ts_var] if ts_back_k > 0 else ts_y_mod}
                            st.session_state['ts_results'] = ts_new_results
                            st.success('Models estimated successfully!')

            #------------------------------------------------------------------------
            # Model outputs
            #------------------------------------------------------------------------
            ts_results = st.session_state['ts_results']
            # any change in the data or in the settings removes the old results
            if ts_results is not None and ts_results["meta"]["sig"] != ts_sig:
                st.session_state['ts_results'] = None
                ts_results = None
            if ts_results is not None:

                ts_meta = ts_results["meta"]
                ts_scale_note = "original scale" if ts_meta["back_k"] > 0 else str(ts_meta["data_label"]) + " scale"

                st.write("")
                st.write("")
                st.header("**Model outputs**")

                #--------------------------------------------------------------------------------------
                # MODEL COMPARISON
                ts_comp_output = st.expander("Model comparison", expanded=False)
                with ts_comp_output:
                    st.write("Model comparison:")
                    ts_comp_df = ts_results["comparison"]
                    ts_comp_show = pd.concat([ts_comp_df[["Specification"]], ts_comp_df.drop(columns=["Specification"]).apply(pd.to_numeric, errors="coerce")], axis=1)
                    st.table(ts_comp_show.style.format(precision=user_precision, na_rep="-"))
                    st.caption("AIC and BIC are only comparable between models with the same differencing (same d and D).")
                    st.caption("AIC and BIC are calculated on the training data (" + str(ts_meta["data_label"]) + "); they are not available for the benchmark.")
                    if ts_meta["do_val"]:
                        st.caption("Test metrics are calculated on the " + ts_scale_note + ". MASE below 1 means that the model beats the in-sample (seasonal) naive forecast.")
                    ts_show_hint("ts_model_results_hints")

                #--------------------------------------------------------------------------------------
                # FULL MODEL OUTPUT
                ts_full_output = st.expander("Full model output", expanded=False)
                with ts_full_output:
                    for ts_nm, ts_mm in ts_results["models"].items():
                        st.markdown("**" + ts_nm + "**")

                        a4, a5 = st.columns(2)
                        with a4:
                            st.write("Model information:")
                            st.table(ts_mm["info"])
                        with a5:
                            st.write("Model statistics:")
                            st.table(ts_mm["stats"].style.format(precision=user_precision, na_rep="-"))
                        ts_show_hint("ts_model_results_hints")
                        if len(ts_mm.get("limit_hits", [])) > 0:
                            st.caption("The automatic search reached its limit for " + ", ".join(ts_mm["limit_hits"]) + " - consider differencing or seasonal terms (or raise the limit in the additional settings). A selected order at its maximum often means that the model is imitating a trend or seasonal pattern.")

                        if ts_mm.get("ma_boundary", False):
                            st.caption("Warning: an MA root is on or very close to the unit circle (limit of invertibility). The standard errors of the coefficients are not reliable - consider other orders or less differencing.")

                        if ts_mm["coef"] is not None:
                            st.write("Coefficients:")
                            st.table(ts_mm["coef"].style.format(precision=user_precision, na_rep="-"))
                            ts_show_hint("ts_coef_hints")

                        st.write("Residual tests:")
                        st.caption("Tests and residual plots use standardised residuals (one-step residuals divided by their predicted standard deviation, start-up observations left out). RMSE and MAE use the raw residuals.")
                        st.table(ts_mm["tests"].style.format(precision=user_precision, na_rep="-"))
                        ts_show_hint("ts_tests_hints")

                        st.write("Observed vs one-step-ahead predictions (training data):")
                        st.plotly_chart(ts_fig_pred(ts_mm["fitted"]["observed"], ts_mm["insample"], pred_name="one-step-ahead prediction"), use_container_width=True)

                        st.write("Residual diagnostics:")
                        if len(ts_mm["resid"]) > 10:
                            st.plotly_chart(ts_fig_resid(ts_mm["resid"]), use_container_width=True)
                        ts_show_hint("ts_resid_hints")
                        st.write("")

                #--------------------------------------------------------------------------------------
                # VALIDATION OUTPUT
                if ts_meta["do_val"]:
                    ts_val_output = st.expander("Validation output", expanded=False)
                    with ts_val_output:
                        st.write("Accuracy on the test data (" + ts_scale_note + "):")
                        a4, a5 = st.columns(2)
                        with a4:
                            st.write("(a) Multi-step predictions from the end of the training data:")
                            st.table(pd.DataFrame.from_dict({k: m["val_metrics"] for k, m in ts_results["models"].items() if m.get("val_metrics") is not None}, orient="index").style.format(precision=user_precision, na_rep="-"))
                        with a5:
                            st.write("(b) One-step-ahead predictions (parameters fixed):")
                            st.table(pd.DataFrame.from_dict({k: m["val_metrics_1"] for k, m in ts_results["models"].items() if m.get("val_metrics_1") is not None}, orient="index").style.format(precision=user_precision, na_rep="-"))
                        ts_show_hint("ts_val_hints")

                        st.write("Test data vs. predictions:")
                        ts_n_test = len(next(iter(ts_results["models"].values()))["val"])
                        ts_obs_view = ts_meta["obs"]
                        if len(ts_results["models"]) > 1:
                            st.plotly_chart(ts_fig_overlay(ts_obs_view.iloc[-max(3 * ts_n_test, 20):], {k: m["val"] for k, m in ts_results["models"].items()}), use_container_width=True)
                        for ts_nm, ts_mm in ts_results["models"].items():
                            st.markdown("**" + ts_nm + "**")
                            st.plotly_chart(ts_fig_pred(ts_obs_view.iloc[-max(5 * ts_n_test, 30):], ts_mm["val"], pred2=ts_mm["val1"], pred_name="multi-step prediction", pred2_name="one-step-ahead prediction"), use_container_width=True)
                            if st.checkbox("Show test data predictions (" + ts_nm + ")", value=False):
                                st.table(ml.ts_show_index(pd.concat([ts_mm["val"], ts_mm["val1"].drop(columns="actual").add_suffix(" (1-step)")], axis=1)).style.format(precision=user_precision, na_rep="-"))

                #--------------------------------------------------------------------------------------
                # FORECAST OUTPUT
                if ts_meta["do_fc"]:
                    ts_fc_output = st.expander("Forecast", expanded=False)
                    with ts_fc_output:
                        st.write(str(ts_meta["h"]) + " steps ahead forecast (" + ts_scale_note + "):")
                        if ts_meta["do_val"]:
                            st.caption("For the forecast, the model orders are kept and the coefficients are re-estimated on all observations (training and test data), so they can differ from those in the full model output.")
                        ts_obs_view = ts_meta["obs"]
                        if len(ts_results["models"]) > 1:
                            st.plotly_chart(ts_fig_overlay(ts_obs_view, {k: m["fc"] for k, m in ts_results["models"].items()}), use_container_width=True)
                        for ts_nm, ts_mm in ts_results["models"].items():
                            st.markdown("**" + ts_nm + "**")
                            if ts_mm.get("ma_boundary_fc", False):
                                st.caption("Warning: in the model used for this forecast an MA root is on or very close to the unit circle.")
                            st.plotly_chart(ts_fig_pred(ts_obs_view, ts_mm["fc"], pred_name="forecast"), use_container_width=True)
                            a4, a5 = st.columns(2)
                            with a4:
                                st.table(ml.ts_show_index(ts_mm["fc"]).style.format(precision=user_precision, na_rep="-"))
                        ts_show_hint("ts_fc_hints")

                #--------------------------------------------------------------------------------------
                # DOWNLOAD
                b64 = base64.b64encode(ts_excel(ts_results))
                dl_file_name = "time series__" + str(ts_meta["df_name"]) + "__" + str(ts_meta["ts_var"]) + ".xlsx"
                st.markdown(
                    f"""
                <a href="data:file/excel_file;base64,{b64.decode()}" id="button_dl" download="{dl_file_name}">Download time series results</a>
                """,
                    unsafe_allow_html=True)
                st.write("")
                st.write("")
                st.write("")
