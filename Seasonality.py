from __future__ import annotations

import pandas as pd
import statsmodels.api as sm
import plotly.express as px
import plotly.io as pio
import plotly.offline as poff

from dataclasses import dataclass
from typing import Optional, Iterable, Sequence, Dict, Any, Union

class SeasonalityStudy():
    """
    SeasonalityStudy

    A small utility class for:
      - loading time-indexed datasets with arbitrary column naming,
      - normalizing column names to a *canonical internal schema*,
      - filtering/slicing/resampling into a single time series,
      - running seasonal decomposition (additive always, multiplicative when valid),
      - returning results in a "long/tidy" format suitable for plotting.
    
    Why this class exists:
      Humans store time series data in CSVs with random column names.
      This class forces the data into a predictable internal representation
      so the rest of your code can stay boring and stable.

    Internal canonical schema:
      - TIME_COL   : name used internally for the datetime column (then index)
      - VALUE_COL  : name used internally for the main numeric series
      - MODEL_COL  : decomposition model label ("Additive", "Multiplicative")
      - TYPE_COL   : component label ("trend", "seasonal", "residual", etc.)
    """

    TIME_COL = "period"
    VALUE_COL = "value"
    MODEL_COL = "model"
    TYPE_COL = "type"
    
    def __init__(self, 
                 dataset_path : str, 
                 isSplitDatetimes : bool = False, 
                 remove_nan : bool =True, 
                 column_map : Optional[Dict[str,str]] = None, 
                 target_tz : Optional[str] = None, 
                 source_tz : Optional[str] = None):
        """
        Parameters
        ----------
        dataset_path:
            Path to the CSV file.

        isSplitDatetimes:
            If False: expects a single datetime-like column that will be mapped to TIME_COL.
            If True : expects split datetime columns (year, month, day, optional hour) and
                     will construct a datetime index from them.

        remove_nan:
            If True, drop rows containing NaN after parsing/indexing.

        column_map:
            Dict describing how to rename *input columns* into the canonical schema.
            Expected keys:
              - "time": input column name from csv that should become TIME_COL
              - "value": input column name from csv that should become VALUE_COL
            Example:
              {"time": "observation_date", "value": "price"}

        target_tz:
            If not None, convert timestamps to this timezone (e.g. "Europe/London").
            If None, keep whatever timezone is present after parsing.

        source_tz:
            Only relevant for split datetime columns (naive by default).
            If provided, interpret the split datetime as being in source_tz and (optionally)
            convert to target_tz.
        """

        if dataset_path is None: 
            raise ValueError(f"{self} : you did not provide file name")

        self.column_map = column_map or {}
        self.df = pd.read_csv(dataset_path)
        self._apply_schema()

        if isSplitDatetimes:
            datetime_columns = self._used_datetime_cols()
            datetime = pd.to_datetime(self.df[datetime_columns], errors='coerce' )
            if datetime.isna().all():
                raise ValueError("Datetime columns found but could not be parsed into valid timestamps")
            
            # Split columns are naive by nature. Localize if you know what timezone they represent.
            if source_tz is not None:
                datetime = datetime.dt.tz_localize(source_tz).dt.tz_convert(target_tz)
            elif target_tz is not None:
                # If user asked for a target tz but didn't provide source tz, assume naive times are already target tz
                datetime = datetime.dt.tz_localize(target_tz)
            self.df[self.TIME_COL] = datetime 
            self.df = self.df.set_index(self.TIME_COL)
        else:
            datetime = pd.to_datetime(self.df[self.TIME_COL], errors='coerce', utc=True)
            if datetime.isna().all():
                raise ValueError(f"Column '{self.TIME_COL}' exists but couldn't be parsed as datetime")
            if target_tz is not None:
                datetime = datetime.dt.tz_convert(target_tz)
            self.df[self.TIME_COL] = datetime
            self.df = self.df.set_index(self.TIME_COL)
        
        # Optional cleanup
        if remove_nan:
            self.df = self.df.dropna()
        
        self.df = self.df.sort_index()

        # populated in skim()/decompose()
        self.series : Optional[pd.Series] = None
        self.result_add = None
        self.result_mult= None

    def skim(self, 
             frequency : str = "ME",
             time_start : Optional[str] = None, 
             time_end : Optional[str] = None,
             used_columns : Optional[Sequence[str]] = None, 
             masks : Optional[Dict[str, Union[Any, Sequence[Any]]]] = None 
             ) -> pd.Series :
        """
        Slice/filter the dataframe and resample into a single series.

        Parameters
        ----------
        time_start, time_end:
            Time bounds for label-based slicing using `.loc[start:end]`.
            Supports partial strings like "2020" or "2020-05".
            Use None for an open interval.

        frequency:
            Resample rule (pandas offset alias), e.g.
              - "H"  hourly
              - "D"  daily
              - "W"  weekly
              - "ME" month-end
              - "MS" month-start

        used_columns:
            Optional list of columns to keep before filtering (performance / cleanliness).
            If provided, make sure it includes VALUE_COL and any mask columns.

        masks:
            Dict of column -> filter value(s)
            - If value is list/tuple/set: keeps rows where df[col].isin(value)
            - Otherwise: keeps rows where df[col] == value
            Example:
              {"fueltype": ["SUN", "WND"], "respondent": "CISO"}

        Returns
        -------
        pandas.Series
            Resampled series (index is datetime, values are aggregated via sum).
            Also stored as `self.series`.
        """

        df_tmp = self.df.copy()
        if used_columns:
            df_tmp = df_tmp[used_columns]
        

        if time_start is not None or time_end is not None:
            df_tmp = df_tmp.loc[time_start:time_end]

        if masks:
            for col, val in masks.items():
                if col not in df_tmp.columns:
                    raise ValueError(f"Mask column '{col}' not in dataframe columns: {list(df_tmp.columns)}")

                if isinstance(val, (list, tuple, set)):
                    df_tmp = df_tmp[df_tmp[col].isin(val)]
                else:
                    df_tmp = df_tmp[df_tmp[col] == val]

        self.series =  df_tmp.resample(rule=frequency)[self.VALUE_COL].sum()
        return self.series

    def decompose(self,period : int = None) -> pd.DataFrame :
        """
        Perform seasonal decomposition on `self.series`.

        Notes
        -----
        - Additive decomposition is always attempted.
        - Multiplicative decomposition is only valid if all values > 0.
          (statsmodels raises ValueError otherwise.)

        Parameters
        ----------
        period:
            Seasonal period (number of observations per cycle).
            Examples:
              - Monthly data with yearly seasonality: period=12
              - Hourly data with daily seasonality : period=24
            If None, statsmodels may try to infer it from index frequency, but inference
            is not always reliable.

        Returns
        -------
        pandas.DataFrame
            Long/tidy table with columns:
              - TIME_COL  (datetime)
              - MODEL_COL ("Additive" or "Multiplicative")
              - TYPE_COL  (component name: original/trend/seasonal/residual/reconstructed)
              - VALUE_COL (numeric values)
        """
        if self.series is None:
            raise ValueError("Run skim() first to create self.series")
    
        self.result_add = sm.tsa.seasonal_decompose(self.series, model='additive', period=period)
        df_result_add = pd.DataFrame(
            {'residual': self.result_add.resid,
             'trend'   : self.result_add.trend,
             'seasonal': self.result_add.seasonal,
            }
        ).dropna()
        df_result_add['reconstructed']   = df_result_add.sum(axis=1)
        df_result_add['original']= self.series 
        df_result_add[self.MODEL_COL]='Additive'
        
        RESULTS = [df_result_add]

        if (self.series > 0).all():
            self.result_mult = sm.tsa.seasonal_decompose(self.series, model="multiplicative", period=period)
            df_result_mult = pd.DataFrame(
                {'residual': self.result_mult.resid,
                'trend'   : self.result_mult.trend,
                'seasonal': self.result_mult.seasonal,
                }
            ).dropna()
            df_result_mult['reconstructed']  = df_result_mult.prod(axis=1)
            df_result_mult['original']= self.series
            df_result_mult[self.MODEL_COL]='Multiplicative'
            RESULTS.append(df_result_mult)

        df_result = pd.concat(RESULTS, axis=0)

        melting_columns = ["original", "trend", "seasonal", "residual", "reconstructed"]
        idx_name = df_result.index.name or self.TIME_COL
        df_result = (df_result
                        .reset_index(self.TIME_COL)
                        .melt(id_vars=[self.MODEL_COL,idx_name], value_vars=melting_columns,var_name=self.TYPE_COL, value_name=self.VALUE_COL)
                        .sort_index()
                        #.sort_values([self.MODEL_COL, idx_name, self.TYPE_COL])
        )
        #df_result.columns = ["model","period","type","values"]
        df_result = df_result.rename(columns={idx_name: self.TIME_COL})
        
        return df_result
        
    def plot(self, 
             result : pd.DataFrame , 
             title : str = "", 
             template : str = "plotly_dark", 
             x_label : str = None,
             y_label : str = None) :
        """
        Plot a long/tidy decomposition dataframe using Plotly.

        Parameters
        ----------
        result:
            Long-form dataframe like the output of `decompose()`.

        title:
            Plot title.
        
        x_label/y_label:
            Plot x / y labels

        template:
            Plotly template name (e.g. "plotly_dark", "plotly_white").

        Returns
        -------
        plotly.graph_objects.Figure
        """

        pio.templates.default = template
        pio.templates[template].layout.update(title=title)
        fig = px.line(
            data_frame=result,
            x = self.TIME_COL,
            y = self.VALUE_COL,
            color='type',
            facet_col='model',
            facet_col_spacing=0.1,
            facet_row = 'type',
            height=800,
            width=1000,
            labels={
                self.TIME_COL: x_label or self.TIME_COL,
                self.VALUE_COL: y_label or self.VALUE_COL,
            }
        )
        fig.update_yaxes(matches=None)
        for attr in dir(fig.layout):
            if attr.startswith('yaxis'):
                axis = getattr(fig.layout, attr)
                if axis:
                    axis.showticklabels = True
        return fig

    def plot_simple(self):        
        """
        Quick diagnostic plots using statsmodels' built-in plotting.

        Returns
        -------
        None
        """
        self.result_add.plot()
        if self.result_mult:
            self.result_mult.plot()

    def inspect(self, columns: Sequence[str]) -> None:
        """
        Print unique combinations of selected columns (quick sanity check).

        Parameters
        ----------
        columns:
            List of column names to display.

        Returns
        -------
        None
        """
        print(self.df[columns].drop_duplicates())

    def _apply_schema(self):
        """
        Rename external dataset columns into the canonical schema defined by TIME_COL/VALUE_COL.

        Uses self.column_map:
          - "time"  -> TIME_COL
          - "value" -> VALUE_COL

        Raises
        ------
        ValueError if TIME_COL or VALUE_COL are missing after rename.
        """

        rename_dict = {}
        if "time" in self.column_map:
            rename_dict[self.column_map["time"]] = self.TIME_COL
        if "value" in self.column_map:
            rename_dict[self.column_map["value"]] = self.VALUE_COL        
        if rename_dict:
            self.df = self.df.rename(columns=rename_dict)
        ##Validate
        required = [self.TIME_COL, self.VALUE_COL]
        missing = [c for c in required if c not in self.df.columns]
        if missing:
            raise ValueError(
                f"Missing required columns after schema mapping: {missing}. "
                f"Available columns: {list(self.df.columns)}"
            )
    
    def _find_col(self, name: str) -> str | None:
        """
        Find a column in self.df using a case/whitespace-insensitive match.

        Parameters
        ----------
        name:
            Canonical name to search for (e.g. "year").

        Returns
        -------
        str | None
            Actual column name if found, else None.
        """
        lookup  = {c.strip().lower() for c in self.df.columns}
        return lookup.get(name.strip().lower())
    
    def _used_datetime_cols(self)-> list[str]:
        """
        Determine which columns to use for split datetime construction.

        Expected (case-insensitive):
          required: year, month, day
          optional: hour

        Returns
        -------
        list[str]
            Actual column names in the dataframe in the order expected by pd.to_datetime.

        Raises
        ------
        ValueError if required columns are missing.
        """
        ##Used for datetime conversions
        required = ["year", "month", "day"]
        optional = ["hour"]

        cols = {p: self._find_col(p) for p in required + optional}
        if any(cols[p] is None for p in required):
            raise ValueError("year/month/day columns are required")

        use_cols = [cols[p] for p in required]
        if cols["hour"]:
            use_cols.append(cols["hour"])
        return use_cols

if __name__ == "__main__":
    print("testing")
    column_map = {"time":"observation_date", "value":"HOUST"}
    ds_housing = SeasonalityStudy(
        dataset_path="data/HOUST.csv", 
        column_map=column_map)
    series_housing = ds_housing.skim(
        frequency="W",
        time_start="2010", time_end="2023", 
        used_columns=['value'])
    result_housing = ds_housing.decompose(period=52)
    figure_housing = ds_housing.plot(result=result_housing, title='Housing', x_label="Month")
    print(figure_housing)
    poff.plot(figure_housing, filename='figures/housingsales_test.html')

