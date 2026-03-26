/*******************************************************************************
* Weather Prediction - SAS Visualization
*******************************************************************************/

%let DATA_PATH = /workspaces/myfolder/.sasuser.workbench/weatherpred/data;

ods graphics on / width=800px height=600px imagefmt=png;


/*******************************************************************************
* SECTION 1: Load Data
*******************************************************************************/

proc import datafile="&DATA_PATH./savanna_preserve/train.csv"
    out=savanna dbms=csv replace;
    guessingrows=max;
run;

proc import datafile="&DATA_PATH./clean_urban_air/train.csv"
    out=urban dbms=csv replace;
    guessingrows=max;
run;

proc import datafile="&DATA_PATH./resilient_fields/train.csv"
    out=fields dbms=csv replace;
    guessingrows=max;
run;


/*******************************************************************************
* SECTION 2: Histograms
*******************************************************************************/

/* Savanna Temperature */
data sav_temp_long;
    set savanna;
    day = "Day 1"; val = temp_prev_d1; output;
    day = "Day 2"; val = temp_prev_d2; output;
    day = "Day 3"; val = temp_prev_d3; output;
    day = "Day 4"; val = temp_prev_d4; output;
    day = "Day 5"; val = temp_prev_d5; output;
    day = "Day 6"; val = temp_prev_d6; output;
    day = "Day 7"; val = temp_prev_d7; output;
    keep day val;
run;

title "Savanna - Temperature by Day";
proc sgpanel data=sav_temp_long;
    panelby day / columns=4 rows=2 novarname;
    histogram val / fillattrs=(color=steelblue) transparency=0.3;
    density val / lineattrs=(color=darkblue thickness=2);
    colaxis label="Temperature (C)";
    rowaxis label="Frequency";
run;
/* Extract MSE */
data sav_mse;
    set sav_fitstats;
    where Label2 contains "Mean Square" and Label1 = "Error";
    MSE = nValue2;
    keep MSE;
run;
proc print data=sav_fitstats;
run;

/* Savanna Humidity */
data sav_hum_long;
    set savanna;
    day = "Day 1"; val = humid_prev_d1; output;
    day = "Day 2"; val = humid_prev_d2; output;
    day = "Day 3"; val = humid_prev_d3; output;
    day = "Day 4"; val = humid_prev_d4; output;
    day = "Day 5"; val = humid_prev_d5; output;
    day = "Day 6"; val = humid_prev_d6; output;
    day = "Day 7"; val = humid_prev_d7; output;
    keep day val;
run;

title "Savanna - Humidity by Day";
proc sgpanel data=sav_hum_long;
    panelby day / columns=4 rows=2 novarname;
    histogram val / fillattrs=(color=forestgreen) transparency=0.3;
    density val / lineattrs=(color=darkgreen thickness=2);
    colaxis label="Humidity (%)";
    rowaxis label="Frequency";
run;

/* Urban AQI */
title "Urban - AQI Distribution";
proc sgplot data=urban;
    histogram us_aqi / fillattrs=(color=coral) transparency=0.3;
    density us_aqi / lineattrs=(color=darkred thickness=2);
    xaxis label="US AQI";
    yaxis label="Frequency";
run;

/* Fields Precipitation */
data fld_prec_long;
    set fields;
    day = "Day 1"; val = precip_prev_d1; output;
    day = "Day 2"; val = precip_prev_d2; output;
    day = "Day 3"; val = precip_prev_d3; output;
    day = "Day 4"; val = precip_prev_d4; output;
    day = "Day 5"; val = precip_prev_d5; output;
    day = "Day 6"; val = precip_prev_d6; output;
    day = "Day 7"; val = precip_prev_d7; output;
    keep day val;
run;

title "Fields - Precipitation by Day";
proc sgpanel data=fld_prec_long;
    panelby day / columns=4 rows=2 novarname;
    histogram val / fillattrs=(color=dodgerblue) transparency=0.3;
    colaxis label="Precipitation (mm)";
    rowaxis label="Frequency";
run;

/* Fields Irradiance */
data fld_irr_long;
    set fields;
    day = "Day 1"; val = irrad_prev_d1; output;
    day = "Day 2"; val = irrad_prev_d2; output;
    day = "Day 3"; val = irrad_prev_d3; output;
    day = "Day 4"; val = irrad_prev_d4; output;
    day = "Day 5"; val = irrad_prev_d5; output;
    day = "Day 6"; val = irrad_prev_d6; output;
    day = "Day 7"; val = irrad_prev_d7; output;
    keep day val;
run;

title "Fields - Irradiance by Day";
proc sgpanel data=fld_irr_long;
    panelby day / columns=4 rows=2 novarname;
    histogram val / fillattrs=(color=gold) transparency=0.3;
    density val / lineattrs=(color=darkorange thickness=2);
    colaxis label="Irradiance (W/m2)";
    rowaxis label="Frequency";
run;


/*******************************************************************************
* SECTION 3: Q-Q Plots
*******************************************************************************/

title "Savanna Temperature - Q-Q Plot";
proc univariate data=savanna;
    var temp_prev_d1;
    qqplot / normal(mu=est sigma=est color=red) square;
run;

title "Urban AQI - Q-Q Plot";
proc univariate data=urban;
    var us_aqi;
    qqplot / normal(mu=est sigma=est color=red) square;
run;

title "Fields Precipitation - Q-Q Plot";
proc univariate data=fields;
    var precip_prev_d1;
    qqplot / normal(mu=est sigma=est color=red) square;
run;

title "Fields Irradiance - Q-Q Plot";
proc univariate data=fields;
    var irrad_prev_d1;
    qqplot / normal(mu=est sigma=est color=red) square;
run;

/*******************************************************************************
* SECTION 4: Regression and Scatter Plots
*******************************************************************************/

/* Savanna Temperature */
proc reg data=savanna noprint;
    model temp_actual = temp_prev_d1 temp_prev_d2 temp_prev_d3 temp_prev_d4
                        temp_prev_d5 temp_prev_d6 temp_prev_d7
                        humid_prev_d1 humid_prev_d2 humid_prev_d3 humid_prev_d4
                        humid_prev_d5 humid_prev_d6 humid_prev_d7;
    output out=sav_pred predicted=pred residual=err;
run;
quit;

title "Savanna - Predicted vs Actual";
proc sgplot data=sav_pred;
    scatter x=temp_actual y=pred /
            markerattrs=(symbol=circlefilled color=steelblue size=6)
            transparency=0.5;
    lineparm x=0 y=0 slope=1 /
             lineattrs=(color=black pattern=dash thickness=2);
    xaxis label="Actual (C)" grid;
    yaxis label="Predicted (C)" grid;
run;

/* Capture fit statistics */
ods exclude all;
ods output FitStatistics=sav_fitstats;

proc reg data=savanna;
    model temp_actual =
        temp_prev_d1 temp_prev_d2 temp_prev_d3 temp_prev_d4
        temp_prev_d5 temp_prev_d6 temp_prev_d7
        humid_prev_d1 humid_prev_d2 humid_prev_d3 humid_prev_d4
        humid_prev_d5 humid_prev_d6 humid_prev_d7;
run;
quit;

ods exclude none;

/* Extract MSE */
data sav_mse;
    set sav_fitstats;
    where Label2 = "MSE";
    MSE = nValue2;
    keep MSE;
run;

proc print data=sav_mse noobs;
    title "Savanna Linear Regression MSE";
run;

/* Fields Irradiance */
proc reg data=fields noprint;
    model irrad_actual = irrad_prev_d1 irrad_prev_d2 irrad_prev_d3 irrad_prev_d4
                         irrad_prev_d5 irrad_prev_d6 irrad_prev_d7
                         precip_prev_d1 precip_prev_d2 precip_prev_d3 precip_prev_d4
                         precip_prev_d5 precip_prev_d6 precip_prev_d7;
    output out=fld_pred predicted=pred residual=err;
run;
quit;

title "Irradiance - Predicted vs Actual";
proc sgplot data=fld_pred;
    scatter x=irrad_actual y=pred /
            markerattrs=(symbol=circlefilled color=gold size=6)
            transparency=0.5;
    lineparm x=0 y=0 slope=1 /
             lineattrs=(color=black pattern=dash thickness=2);
    xaxis label="Actual (W/m2)" grid;
    yaxis label="Predicted (W/m2)" grid;
run;

title "Irradiance - Error Distribution";
proc sgplot data=fld_pred;
    histogram err / fillattrs=(color=gold) transparency=0.3;
    density err / lineattrs=(color=darkorange thickness=2);
    refline 0 / axis=x lineattrs=(color=black pattern=dash);
    xaxis label="Error (W/m2)";
    yaxis label="Frequency";
run;

ods graphics off;
title;
