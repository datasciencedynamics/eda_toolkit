import os
import gc
import sys
import inspect
import re
import weakref
from numpy.testing import verbose
import pandas as pd
import numpy as np
import warnings
from itertools import combinations
from scipy.stats import ttest_ind, chi2_contingency, fisher_exact
from tqdm import tqdm
from pathlib import Path

from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Union

if TYPE_CHECKING:
    from pandas.io.formats.style import Styler

from typing import Optional, List, Union, Tuple, Dict, Any

PathLike = Union[str, Path]


if sys.version_info >= (3, 7):
    from datetime import datetime
else:
    import datetime

from ._data_manager_utils import _df_to_markdown, _flag_iqr, _flag_zscore

################################################################################
############################# Path Directories #################################
################################################################################

def ensure_directory(path: PathLike) -> None:
    """
    Ensure that the directory exists. If not, create it.
    """

    if not os.path.exists(path):
        os.makedirs(path)
        print(f"Created directory: {path}")
    else:
        print(f"Directory exists: {path}")


################################################################################
######################### Read CSV with Progress Bar ###########################
################################################################################

def read_csv_with_progress(
    file_path,
    nrows=None,
    chunksize=10000,
    low_memory=False,
    **kwargs,
):
    """
    Read a CSV file with a progress bar. Optionally limit to the first
    `nrows` rows.

    Parameters:
    - file_path (str): Path to the CSV file.
    - nrows (int or None): If specified, limits the number of rows read.
    - chunksize (int): Number of rows per chunk. Default is 10,000.
    - low_memory (bool): If False, disables mixed-type inference for
      better dtype consistency at the cost of higher memory usage.
      Default is False.
    - **kwargs: Additional keyword arguments passed to pd.read_csv
      (e.g. sep, encoding, usecols, dtype, skiprows). Note that
      `chunksize` cannot be passed via kwargs — use the explicit
      parameter instead.

    Returns:
    - pd.DataFrame: DataFrame containing the read data.

    Raises:
    - ValueError: If `chunksize` is passed via kwargs.
    """
    if "chunksize" in kwargs:
        raise ValueError(
            "Pass `chunksize` as a direct argument, not via kwargs."
        )

    # Count total lines (minus header)
    with open(file_path, "r") as f:
        total_lines = sum(1 for _ in f) - 1  # exclude header

    # Suppress DtypeWarning
    warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)

    chunks = []
    total_read = 0

    with tqdm(
        total=nrows if nrows else total_lines,
        desc=f"Reading {file_path}",
        unit="line",
    ) as pbar:
        for chunk in pd.read_csv(
            file_path,
            chunksize=chunksize,
            low_memory=low_memory,
            **kwargs,
        ):
            if nrows:
                remaining = nrows - total_read
                if remaining <= 0:
                    break
                chunk = chunk.head(remaining)
            chunks.append(chunk)
            read_now = len(chunk)
            total_read += read_now
            pbar.update(read_now)
            if nrows and total_read >= nrows:
                break

    return pd.concat(chunks, ignore_index=True)

################################################################################
############################ Generate Random IDs ###############################
################################################################################


def add_ids(
    df: pd.DataFrame,
    id_colname: str = "ID",
    num_digits: int = 9,
    seed: Optional[int] = None,
    set_as_index: bool = False,
) -> pd.DataFrame:
    """
    Add a column of unique IDs with a specified number of digits to the DataFrame.

    This function ensures all generated IDs are unique, even for large datasets,
    by tracking and resolving potential collisions during ID generation.

    Parameters:
    -----------
    df : pd.DataFrame
        The DataFrame to which IDs will be added.
    id_colname : str, optional
        The name of the new column for the unique IDs (default is "ID").
    num_digits : int, optional
        The number of digits for the unique IDs (default is 9). The first digit
        will always be non-zero to ensure proper formatting.
    seed : int, optional
        Seed for the random number generator to ensure reproducibility
        (default is None).
    set_as_index : bool, optional
        If True, the generated ID column will be set as the index of the
        DataFrame (default is False).

    Returns:
    --------
    pd.DataFrame
        The updated DataFrame with a new column of unique IDs. If `set_as_index`
        is True, the new ID column will replace the existing index.

    Raises:
    -------
    ValueError
        If the number of rows in the DataFrame exceeds the pool of possible
        unique IDs for the specified `num_digits`.

    Notes:
    ------
    - The function ensures all IDs are unique by resolving potential collisions
      during generation, even for large datasets.
    - The total pool size of unique IDs is determined by `9 * (10^(num_digits - 1))`,
      since the first digit must be non-zero.
    - If `set_as_index` is False, the ID column will be added as the first column
      in the DataFrame.
    - Warnings are printed if the number of rows in the DataFrame approaches the
      pool size of possible unique IDs, recommending increasing `num_digits`.
    - Setting a random seed ensures reproducibility of the generated IDs.
    """

    # Check if the DataFrame index is unique
    if df.index.is_unique:
        print("The DataFrame index is unique.")
    else:
        print("Warning: The DataFrame index is not unique.")
        print("Duplicate index entries:", df.index[df.index.duplicated()].tolist())

    # Calculate the total pool size of possible unique IDs
    pool_size = 9 * (10 ** (num_digits - 1))  # First digit is non-zero
    n_rows = len(df)

    # Check if the number of rows exceeds or approaches the pool size
    if n_rows > pool_size:
        raise ValueError(
            f"The number of rows ({n_rows}) exceeds the total pool of possible "
            f"unique IDs ({pool_size}). Increase the number of digits to avoid "
            f"this issue."
        )
    elif n_rows > pool_size * 0.9:
        print(
            f"Warning: The number of rows ({n_rows}) is approaching the pool of "
            f"possible unique IDs ({pool_size}). Consider increasing the number "
            f"of digits."
        )

    # Set the random seed for reproducibility
    np.random.seed(seed)

    # Initialize a set to track generated IDs for uniqueness
    unique_ids = set()
    ids = []

    while len(ids) < n_rows:
        # Generate random IDs
        first_digits = np.random.choice(list("123456789"), size=n_rows - len(ids))
        other_digits = np.random.choice(
            list("0123456789"), size=(n_rows - len(ids), num_digits - 1)
        )
        batch_ids = [fd + "".join(od) for fd, od in zip(first_digits, other_digits)]

        # Filter out duplicates and add unique IDs
        for id_ in batch_ids:
            if id_ not in unique_ids:
                ids.append(id_)
                unique_ids.add(id_)

    # Assign the unique IDs to the DataFrame
    df[id_colname] = ids

    if set_as_index:
        # Optionally set the new ID column as the index
        df = df.set_index(id_colname)
    else:
        # Ensure the new ID column is the first column
        columns = [id_colname] + [col for col in df.columns if col != id_colname]
        df = df[columns]

    return df


################################################################################
################################# Trailing Periods #############################
################################################################################


def strip_trailing_period(df: pd.DataFrame, column_name: str) -> pd.DataFrame:
    """
    Remove trailing periods from values in a specified column of a DataFrame.

    This function processes values in the specified column to remove trailing
    periods, handling both strings and numeric values (including those represented
    as strings). The function preserves the original data type wherever possible.

    Parameters:
    -----------
    df : pandas.DataFrame
        The DataFrame containing the column to be processed.

    column_name : str
        The name of the column containing values with potential trailing periods.

    Returns:
    --------
    The updated DataFrame with trailing periods removed from the specified column.

    Notes:
    ------
    - For string values, trailing periods are stripped directly.
    - For numeric values represented as strings (e.g., "1234."), the trailing
      period is removed, and the value is converted back to a numeric type if
      possible.
    - NaN values are preserved and remain unprocessed.
    - Non-string and non-numeric types are returned as-is.

    Raises:
    -------
    ValueError
        If the specified `column_name` does not exist in the DataFrame, pandas
        will raise a `ValueError`.
    """

    def fix_value(value):
        # Process only if the value is not NaN
        if pd.notnull(value):
            # Handle strings
            if isinstance(value, str) and value.endswith("."):
                return value.rstrip(".")
            # Handle floats represented as strings
            value_str = str(value)
            if value_str.endswith("."):
                value_str = value_str.rstrip(".")
                try:
                    return float(value_str)  # Convert back to float if possible
                except ValueError:
                    return value_str  # Fallback to string if conversion fails
        return value  # Return as is for NaN or other types

    # Apply the fix_value function to the specified column
    df[column_name] = df[column_name].apply(fix_value)

    return df


################################################################################
########################### Standardized Dates #################################
################################################################################


# Function to parse and standardize date strings based on the new rule
def parse_date_with_rule(date_str: str) -> str:
    """
    Parse and standardize date strings based on the provided rule.

    This function takes a date string and standardizes it to the ISO 8601 format
    (YYYY-MM-DD). It assumes dates are provided in either day/month/year or
    month/day/year format. The function first checks if the first part of the
    date string (day or month) is greater than 12, which unambiguously indicates
    a day/month/year format. If the first part is 12 or less, the function
    attempts to parse the date as month/day/year, falling back to day/month/year
    if the former raises a ValueError due to an impossible date (e.g., month
    being greater than 12).

    Parameters:
        date_str (str): A date string to be standardized.

    Returns:
        str: A standardized date string in the format YYYY-MM-DD.

    Raises:
        ValueError: If date_str is in an unrecognized format or if the function
        cannot parse the date.
    """

    parts = date_str.split("/")
    # If the first part is greater than 12, it can only be a day, thus d/m/Y
    if int(parts[0]) > 12:
        return datetime.strptime(date_str, "%d/%m/%Y").strftime("%Y-%m-%d")
    # Otherwise, try both formats where ambiguity exists
    else:
        try:
            return datetime.strptime(date_str, "%d/%m/%Y").strftime("%Y-%m-%d")
        except ValueError:
            return datetime.strptime(date_str, "%m/%d/%Y").strftime("%Y-%m-%d")


################################################################################
############################### DataFrame Profiler #############################
################################################################################


def dataframe_profiler(
    df: pd.DataFrame,
    background_color: Optional[str] = None,
    return_df: bool = False,
    sort_cols_alpha: bool = False,
) -> Union[pd.DataFrame, "Styler"]:
    """
    Analyze DataFrame columns to provide a profile of summary statistics such as
    data type, null counts, unique values, and most frequent values.

    Parameters:
    -----------
    df : pandas.DataFrame
        The DataFrame to analyze.

    background_color : str, optional
        Hex color code or color name for background styling in the output
        DataFrame. Applies to specific columns such as unique value totals
        and percentages. Defaults to None.

    return_df : bool, optional
        If True, returns the plain DataFrame with the summary statistics.
        If False, returns a styled DataFrame for visual presentation
        (default). In terminal environments, always returns the plain
        DataFrame regardless of this setting.

    sort_cols_alpha : bool, optional
        If True, sorts columns in alphabetical order before returning the
        DataFrame. Applies to both plain and styled outputs. Defaults to False.

    Returns:
    --------
    pandas.DataFrame
        - If `return_df` is True or the function is running in a terminal
          environment, returns the plain DataFrame containing column summary
          statistics.
        - Otherwise, returns a styled DataFrame with optional background color
          for specific columns, when running in a Jupyter Notebook.

        The summary DataFrame includes the following columns:
        - column: Column name
        - dtype: Data type of the column
        - null_total: Total number of null values
        - null_pct: Percentage of null values
        - unique_values_total: Total number of unique values
        - max_unique_value: The most frequent value
        - max_unique_value_total: Frequency of the most frequent value
        - max_unique_value_pct: Percentage of the most frequent value

    Notes:
    ------
    - The function automatically detects whether it is running in a Jupyter
      Notebook (using `ipykernel`) or a terminal environment and adjusts the
      output accordingly.
    - In Jupyter environments, it attempts to style the output using Pandas'
      Styler. If `hide` is deprecated in the installed Pandas version, it uses
      `hide_index` as a fallback.
    - The function uses a `tqdm` progress bar to indicate the processing
      status of columns.
    - NaN values and empty strings are preprocessed to ensure consistent
      handling in the summary statistics.
    """

    print("Shape: ", df.shape, "\n")
    start_time = (
        datetime.now() if sys.version_info >= (3, 7) else datetime.datetime.now()
    )

    # Convert dbdate dtype to datetime
    for col in df.columns:
        if df[col].dtype == "dbdate":
            df[col] = pd.to_datetime(df[col], errors="coerce")
    # Null pre-processing with Pandas NA
    df = df.fillna(pd.NA)
    # Replace empty strings with Pandas NA
    df = df.apply(
        lambda col: col.map(
            lambda x: pd.NA if isinstance(x, str) and x == "" else x,
        )
    )
    # Begin Process...
    columns_value_counts = []

    # Wrap the column iteration in tqdm for a progress bar
    for col in tqdm(df.columns, desc="Processing columns"):
        col_str = df[col].astype(str).replace("<NA>", "null").replace("NaT", "null")
        value_counts = col_str.value_counts()
        max_unique_value = value_counts.index[0]
        max_unique_value_total = value_counts.iloc[0]
        columns_value_counts.append(
            {
                "column": col,
                "dtype": df[col].dtype,
                "null_total": df[col].isnull().sum(),
                "null_pct": round(df[col].isnull().sum() / df.shape[0] * 100, 2),
                "unique_values_total": df[col].nunique(),
                "max_unique_value": max_unique_value,
                "max_unique_value_total": max_unique_value_total,
                "max_unique_value_pct": round(
                    max_unique_value_total / df.shape[0] * 100, 2
                ),
            }
        )
    stop_time = (
        datetime.now() if sys.version_info >= (3, 7) else datetime.datetime.now()
    )
    print()
    print(
        "Total seconds of processing time:",
        (stop_time - start_time).total_seconds(),
    )
    print()
    if sort_cols_alpha:
        result_df = pd.DataFrame(columns_value_counts).sort_values(by="column")
    else:
        result_df = pd.DataFrame(columns_value_counts)

    # Detect environment (Jupyter Notebook or terminal)
    is_notebook_env = "ipykernel" in sys.modules

    if return_df or not is_notebook_env:
        # Return the plain DataFrame for terminal environments or if explicitly requested
        return result_df
    else:
        ## Output, try/except, accounting for the potential of Python version with
        ## the styler as hide_index() is deprecated since Pandas 1.4, in such cases,
        ## hide() is used instead
        # Return the styled DataFrame for Jupyter environments
        if sort_cols_alpha:
            # Sort the DataFrame alphabetically before styling
            try:
                styled_result = (
                    result_df.sort_values(by="column")
                    .style.hide()
                    .format(precision=2)
                    .set_properties(
                        subset=[
                            "unique_values_total",
                            "max_unique_value",
                            "max_unique_value_total",
                            "max_unique_value_pct",
                        ],
                        **(
                            {"background-color": background_color}
                            if background_color
                            else {}
                        ),
                    )
                )
            except AttributeError:
                # Fallback for Pandas versions where `hide()` is deprecated
                styled_result = (
                    result_df.sort_values(by="column")
                    .style.hide_index()
                    .format(precision=2)
                    .set_properties(
                        subset=[
                            "unique_values_total",
                            "max_unique_value",
                            "max_unique_value_total",
                            "max_unique_value_pct",
                        ],
                        **(
                            {"background-color": background_color}
                            if background_color
                            else {}
                        ),
                    )
                )
        else:
            # Do not sort columns alphabetically
            try:
                styled_result = (
                    result_df.style.hide()
                    .format(precision=2)
                    .set_properties(
                        subset=[
                            "unique_values_total",
                            "max_unique_value",
                            "max_unique_value_total",
                            "max_unique_value_pct",
                        ],
                        **(
                            {"background-color": background_color}
                            if background_color
                            else {}
                        ),
                    )
                )
            except AttributeError:
                # Fallback for Pandas versions where `hide()` is deprecated
                styled_result = (
                    result_df.style.hide_index()
                    .format(precision=2)
                    .set_properties(
                        subset=[
                            "unique_values_total",
                            "max_unique_value",
                            "max_unique_value_total",
                            "max_unique_value_pct",
                        ],
                        **(
                            {"background-color": background_color}
                            if background_color
                            else {}
                        ),
                    )
                )

        return styled_result


################################################################################
############################ Summarize All Combinations ########################
################################################################################


def summarize_all_combinations(
    df: pd.DataFrame,
    variables: List[str],
    data_path: Union[str, Path] = None,
    data_name: str = None,
    min_length: int = 2,
) -> Tuple[Dict[Tuple[str, ...], pd.DataFrame], List[Tuple[str, ...]]]:
    """
    Generate summary tables for all possible combinations of the specified
    variables in the DataFrame and optionally save them to an Excel file
    with detailed formatting.

    Parameters:
    -----------
    df : pandas.DataFrame
        The DataFrame containing the data.

    variables : list of str
        List of column names from the DataFrame to generate combinations.

    data_path : str, optional
        Directory path where the output Excel file will be saved. Required
        only if saving the results to a file.

    data_name : str, optional
        Name of the output Excel file. Required only if saving the results
        to a file.

    min_length : int, optional (default=2)
        Minimum size of the combinations to generate.

    Returns:
    --------
    summary_tables : dict
        A dictionary where keys are tuples of column names (combinations) and
        values are the corresponding summary DataFrames.

    all_combinations : list of tuple
        A list of all generated combinations, where each combination is
        represented as a tuple of column names.

    Notes:
    ------
    - **Combination Generation**:
        - Generates all combinations of the specified variables with a size
          greater than or equal to `min_length`.
        - Uses **`tqdm`** for progress tracking during combination generation.
    - **Excel Output (optional)**:
        - If both `data_path` and `data_name` are provided, results are saved
          to an Excel file with a "Table of Contents" sheet linking to each
          combination sheet.
        - Sheet names are truncated to 31 characters to meet Excel's limitations.
    - **Formatting**:
        - Headers in all sheets are bold, left-aligned, and borderless.
        - Columns are auto-fitted based on content length for improved readability.
        - A left-aligned format is applied to all columns.
    - **Progress Tracking**:
        - The function uses **`tqdm`** progress bars for tracking combination
          generation, writing the Table of Contents, and writing summary tables
          to Excel.

    Raises:
    -------
    ValueError
        If the `variables` list is empty or not provided.

    Outputs:
    --------
    - If `data_path` and `data_name` are provided:
        - An Excel file at the specified path with the following:
            - A "Table of Contents" sheet linking to all combination sheets.
            - Individual sheets for each variable combination summarizing counts
              and proportions.
    - If not provided:
        - The function still returns all generated summary tables and combinations
          without writing any files.
    """

    summary_tables = {}
    grand_total = len(df)
    all_combinations = []

    df_copy = df.copy()

    # Calculate total number of combinations for smoother tqdm updates
    total_combinations = sum(
        len(list(combinations(variables, i)))
        for i in range(min_length, len(variables) + 1)
    )

    # First tqdm for combination generation
    with tqdm(total=total_combinations, desc="Generating combinations") as pbar:
        for i in range(min_length, len(variables) + 1):
            for combination in combinations(variables, i):
                all_combinations.append(combination)
                for col in combination:
                    df_copy[col] = df_copy[col].astype(str)

                count_df = (
                    df_copy.groupby(list(combination)).size().reset_index(name="Count")
                )
                count_df["Proportion"] = (count_df["Count"] / grand_total * 100).fillna(
                    0
                )
                summary_tables[tuple(combination)] = count_df

                # Update progress bar manually for smoother updates
                pbar.update(1)

    sheet_names = [
        ("_".join(combination)[:31]) for combination in summary_tables.keys()
    ]
    descriptions = [
        "Summary for " + ", ".join(combination) for combination in summary_tables.keys()
    ]
    legend_df = pd.DataFrame(
        {"Sheet Name": sheet_names, "Description": descriptions},
    )

    file_path = f"{data_path}/{data_name}"

    if data_path and data_name:
        file_path = Path(data_path) / data_name
        # Writing to Excel with progress tracking
        with pd.ExcelWriter(file_path, engine="xlsxwriter") as writer:
            # Write the Table of Contents (legend sheet)
            legend_df.to_excel(writer, sheet_name="Table of Contents", index=False)

            workbook = writer.book
            toc_worksheet = writer.sheets["Table of Contents"]

            # Add hyperlinks to the sheet names
            for i, sheet_name in enumerate(
                tqdm(sheet_names, desc="Writing Table of Contents", leave=False),
                start=2,
            ):
                cell = f"A{i}"
                toc_worksheet.write_url(
                    cell, f"internal:'{sheet_name}'!A1", string=sheet_name
                )

            # Set column widths and alignment for Table of Contents
            toc_worksheet.set_column("A:A", 50)  # Set width for column A (Sheet Name)
            toc_worksheet.set_column("B:B", 100)  # Set width for column B (Description)

            # Create a format for left-aligned text
            cell_format = workbook.add_format({"align": "left"})
            toc_worksheet.set_column("A:A", 50, cell_format)  # Column A
            toc_worksheet.set_column("B:B", 100, cell_format)  # Column B

            # Format the header row of Table of Contents
            header_format_toc = workbook.add_format(
                {"bold": True, "align": "left", "border": 0}
            )
            toc_worksheet.write_row("A1", legend_df.columns, header_format_toc)

            # Define a format with no borders for the header row in other sheets
            header_format_no_border = workbook.add_format(
                {"bold": True, "border": 0, "align": "left"}
            )

            # Define a format for left-aligned text in other sheets
            left_align_format = workbook.add_format({"align": "left"})

            # Third tqdm for writing summary tables
            for sheet_name, table in tqdm(
                summary_tables.items(),
                desc="Writing summary tables",
                leave=True,
            ):
                sheet_name_str = "_".join(sheet_name)[
                    :31
                ]  # Ensure sheet name is <= 31 characters
                table.to_excel(writer, sheet_name=sheet_name_str, index=False)

                worksheet = writer.sheets[sheet_name_str]

                # Apply format to the header row (top row)
                for col_num, col_name in enumerate(table.columns):
                    worksheet.write(0, col_num, col_name, header_format_no_border)

                # Apply left alignment to all columns
                for row_num in range(1, len(table) + 1):
                    for col_num in range(len(table.columns)):
                        worksheet.write(
                            row_num,
                            col_num,
                            table.iloc[row_num - 1, col_num],
                            left_align_format,
                        )

                # Auto-fit all columns with added space
                for col_num, col_name in enumerate(table.columns):
                    max_length = max(
                        table[col_name].astype(str).map(len).max(), len(col_name)
                    )
                    worksheet.set_column(
                        col_num, col_num, max_length + 2, left_align_format
                    )
        # Add the Writing to Excel progress bar after everything else
        with tqdm(desc="Finalizing Excel file", total=1, leave=True) as pbar:
            pbar.update(1)

        print(f"Data saved to {file_path}")

    else:
        print("Excel export skipped (no path or filename provided).")

    return summary_tables, all_combinations


################################################################################
############################ Save DataFrames to Excel ##########################
################################################################################


def save_dataframes_to_excel(
    file_path: Union[str, Path],
    df_dict: Dict[str, pd.DataFrame],
    decimal_places: int = 0,
) -> None:
    """
    Save multiple DataFrames to separate sheets in an Excel file with customized
    formatting, including column autofit, numeric formatting, and progress
    tracking.

    Parameters:
    -----------
    file_path : str
        Full path to the output Excel file.

    df_dict : dict
        Dictionary where keys are sheet names and values are DataFrames to save
        to those sheets.

    decimal_places : int, optional (default=0)
        Number of decimal places to round numeric columns. If set to 0, numeric
        columns will be saved as integers.

    Notes:
    ------
    - Columns are automatically adjusted to fit their content and left-aligned.
    - Numeric columns are rounded to the specified decimal places and formatted
      accordingly. If `decimal_places` is 0, numeric columns are saved as integers.
    - Headers are bold, left-aligned, and have no borders.
    - The function uses **`tqdm`** to display a progress bar for tracking the
      saving of DataFrames to Excel sheets.
    - This function requires the `xlsxwriter` library for writing Excel files.
    - Non-numeric columns are left-aligned by default.

    Raises:
    -------
    ValueError
        If `df_dict` is empty or not provided, a `ValueError` will be raised.
    """

    with pd.ExcelWriter(file_path, engine="xlsxwriter") as writer:
        workbook = writer.book

        # Customize header format (remove borders)
        header_format = workbook.add_format(
            {
                "bold": True,
                "text_wrap": True,
                "valign": "top",
                "border": 0,  # Remove borders
                "align": "left",  # Left align
            }
        )

        # Customize cell format (left align)
        cell_format_left = workbook.add_format({"align": "left"})  # Left align

        # Customize number format based on decimal_places
        if decimal_places == 0:
            number_format_str = "0"
            cell_format_number = workbook.add_format(
                {
                    "align": "left",
                    "num_format": number_format_str,
                }  # Left align  # Number format
            )
        else:
            number_format_str = f"0.{decimal_places * '0'}"
            cell_format_number = workbook.add_format(
                {
                    "align": "left",
                    "num_format": number_format_str,
                }  # Left align  # Number format
            )

        # Write each DataFrame to its respective sheet
        with tqdm(total=len(df_dict), desc="Saving DataFrames", leave=True) as pbar:
            for sheet_name, df in df_dict.items():
                # Round numeric columns to the specified number of decimal places
                df = df.round(decimal_places)
                if decimal_places == 0:
                    df = df.apply(
                        lambda x: (
                            x.astype(int) if pd.api.types.is_numeric_dtype(x) else x
                        )
                    )
                df.to_excel(writer, sheet_name=sheet_name, index=False)
                worksheet = writer.sheets[sheet_name]

                # Write header with custom format
                for col_num, value in enumerate(df.columns.values):
                    worksheet.write(0, col_num, value, header_format)

                # Auto-fit all columns with added space
                for col_num, col_name in enumerate(df.columns):
                    max_length = max(
                        df[col_name].astype(str).map(len).max(),
                        len(col_name),
                    )
                    # Determine if the column is numeric by dtype
                    if pd.api.types.is_numeric_dtype(df[col_name]):
                        worksheet.set_column(
                            col_num, col_num, max_length + 2, cell_format_number
                        )
                    else:
                        worksheet.set_column(
                            col_num, col_num, max_length + 2, cell_format_left
                        )

                pbar.update(1)  # Update the progress bar for each sheet

    print(f"DataFrames saved to {file_path}")


################################################################################
############################## Table 1 Generator ###############################
################################################################################


def table1_to_str(
    df: pd.DataFrame,
    float_precision: int = 2,
    max_col_width: int = 18,
    padding: int = 1,
) -> str:
    """
    Pretty-print a summary table (like Table 1) with clean alignment.
    """
    if df is None or df.empty:
        return "[Empty Table]"

    def format_val(val):
        if pd.isna(val):
            return ""
        elif isinstance(val, float):
            return f"{val:.{float_precision}f}"
        else:
            return str(val)

    formatted = df.copy()
    for col in formatted.columns:
        formatted[col] = formatted[col].map(format_val)

    col_widths = {
        col: min(max(len(col), formatted[col].str.len().max()), max_col_width)
        for col in formatted.columns
    }

    def pad(val, width):
        val = val[:width]
        return f"{' ' * padding}{val:<{width}}{' ' * padding}"

    header = "|".join([pad(col, col_widths[col]) for col in formatted.columns])
    separator = "|".join(
        ["-" * (col_widths[col] + 2 * padding) for col in formatted.columns]
    )
    rows = [
        "|".join([pad(val, col_widths[col]) for col, val in row.items()])
        for _, row in formatted.iterrows()
    ]

    return "\n".join([header, separator] + rows)


class TableWrapper:
    """
    Wraps a DataFrame to override its string output without affecting
    Jupyter display. Preserves pretty-print when modifying the DataFrame.
    """

    def __init__(self, df: pd.DataFrame, string: str) -> None:
        self._df = df
        self._string = string

    def __str__(self) -> str:
        return self._string

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._df, attr)

    def __getitem__(self, key: Any) -> Any:
        return self._df[key]

    def __len__(self) -> int:
        return len(self._df)

    def __iter__(self):
        return iter(self._df)

    def drop(self, *args: Any, **kwargs: Any) -> "TableWrapper":
        """
        Allows dropping rows or columns while preserving pretty-print formatting.
        """
        dropped_df = self._df.drop(*args, **kwargs)
        return TableWrapper(dropped_df, table1_to_str(dropped_df))


def generate_table1(
    df: pd.DataFrame,
    apply_bonferroni: bool = False,
    apply_bh_fdr: bool = False,
    categorical_cols: Optional[List[str]] = None,
    continuous_cols: Optional[List[str]] = None,
    decimal_places: int = 2,
    export_markdown: bool = False,
    drop_columns: Optional[Union[str, List[str]]] = None,
    drop_variables: Optional[Union[str, List[str]]] = None,
    markdown_path: Optional[Union[str, Path]] = None,
    max_categories: Optional[int] = None,
    detect_binary_numeric: bool = True,
    return_markdown_only: bool = False,
    value_counts: bool = False,
    include_types: str = "both",  # "continuous", "categorical", or "both"
    combine: bool = True,
    groupby_col: Optional[str] = None,
    use_fisher_exact: bool = False,
    use_welch: bool = True,
    proportion_relative_to_cohort: bool = True,
    include_overall: bool = True,
) -> Union[
    pd.DataFrame,
    Tuple[pd.DataFrame, pd.DataFrame],
    str,
    Dict[str, str],
    Tuple[str, str],
]:
    """
    Generate a summary table (Table 1) for a given DataFrame.
    """

    if apply_bonferroni and apply_bh_fdr:
        raise ValueError(
            f"Cannot apply both Bonferroni and Benjamini-Hochberg corrections "
            f"simultaneously. Choose one."
        )

    valid_types = {"categorical", "continuous", "both"}
    if include_types not in valid_types:
        raise ValueError(
            f"Invalid include_types: '{include_types}'. Must be one of {valid_types}."
        )

    if isinstance(drop_columns, str):
        drop_columns = [drop_columns]
    if isinstance(drop_variables, str):
        drop_variables = [drop_variables]

    if categorical_cols is None:
        categorical_cols = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()
    if continuous_cols is None:
        continuous_cols = (
            df.select_dtypes(include=["number"])
            .columns.difference(categorical_cols)
            .tolist()
        )

    # slice copy [:] protects against skipping elements during in-place
    # modification of continuous_cols while iterating
    if detect_binary_numeric:
        for col in continuous_cols[:]:
            unique_vals = df[col].dropna().unique()
            if len(unique_vals) <= 2:
                categorical_cols.append(col)
                continuous_cols.remove(col)

    total_rows = len(df)
    continuous_parts = []
    categorical_parts = []

    if groupby_col:
        group_vals = df[groupby_col].dropna().unique()
        if len(group_vals) != 2:
            raise ValueError(
                "groupby_col must have exactly two groups for p-value calculation."
            )
        g1, g2 = group_vals
        group1_label = f"{g1} (n = {len(df[df[groupby_col] == g1]):,})"
        group2_label = f"{g2} (n = {len(df[df[groupby_col] == g2]):,})"

    if include_types in ["continuous", "both"]:
        for col in continuous_cols:
            series = df[col]
            non_missing = series.dropna()
            row = {
                "Variable": col,
                "Type": "Continuous",
                "Mean": round(non_missing.mean(), decimal_places),
                "SD": round(non_missing.std(), decimal_places),
                "Median": round(non_missing.median(), decimal_places),
                "Min": round(non_missing.min(), decimal_places),
                "Max": round(non_missing.max(), decimal_places),
                "Mode": (
                    round(non_missing.mode().iloc[0], decimal_places)
                    if not non_missing.mode().empty
                    else ""
                ),
                "Missing (n)": series.isna().sum(),
                "Missing (%)": 100 * series.isna().mean(),
                "Count": non_missing.count(),
                "Proportion (%)": 100 * non_missing.count() / total_rows,  
            }
            if groupby_col:
                x1 = df[df[groupby_col] == g1][col].dropna()
                x2 = df[df[groupby_col] == g2][col].dropna()
                if use_welch:
                    print(f"Using Welch's t-test for continuous variable: {col}")
                    _, p = ttest_ind(x1, x2, equal_var=False)
                else:
                    print(f"Using Student's t-test for continuous variable: {col}")
                    _, p = ttest_ind(x1, x2, equal_var=True)

                row[group1_label] = (
                    f"{x1.mean():.{decimal_places}f} "
                    f"({x1.std():.{decimal_places}f})"
                )
                row[group2_label] = (
                    f"{x2.mean():.{decimal_places}f} "
                    f"({x2.std():.{decimal_places}f})"
                )
                row["_raw_pval"] = p
                row["P-value"] = round(p, decimal_places)
            continuous_parts.append(row)

    if include_types in ["categorical", "both"]:
        for col in categorical_cols:
            series = df[col]
            missing_n = series.isna().sum()
            missing_pct = 100 * missing_n / total_rows
            mode_val = series.mode().iloc[0] if not series.mode().empty else ""

            if groupby_col:
                if series.dropna().empty:
                    summary_row = {
                        "Variable": col, "Type": "Categorical",
                        "Mean": "", "SD": "", "Median": "", "Min": "", "Max": "",
                        "Mode": mode_val,
                        "Missing (n)": missing_n, "Missing (%)": missing_pct,
                        "Count": 0, "Proportion (%)": 0,
                        group1_label: "0 (0.00%)",
                        group2_label: "0 (0.00%)",
                        "P-value": "",
                    }
                    categorical_parts.append(summary_row)
                    continue

                ct = pd.crosstab(df[col], df[groupby_col])
                ## warn instead of silently dropping non-2-column tables
                if ct.shape[1] != 2:
                    import warnings
                    warnings.warn(
                        f"Skipping '{col}': crosstab has {ct.shape[1]} group "
                        f"columns, expected 2. Check `groupby_col` values.",
                        UserWarning,
                        stacklevel=2,
                    )
                    continue

                if use_fisher_exact and ct.shape[0] == 2:
                    print(f"Using Fisher's Exact Test for variable: {col}")
                    _, p = fisher_exact(ct.to_numpy())
                else:
                    if use_fisher_exact:
                        print(
                            f"Fisher's Exact Test requires a 2x2 table. "
                            f"Falling back to chi-squared for '{col}'."
                        )
                    else:
                        print(f"Using Chi-squared test for variable: {col}")
                    _, p, _, _ = chi2_contingency(ct)

                summary_row = {
                    "Variable": col,
                    "Type": "Categorical",
                    "Mean": "",
                    "SD": "",
                    "Median": "",
                    "Min": "",
                    "Max": "",
                    "Mode": mode_val,
                    "Missing (n)": missing_n,
                    "Missing (%)": missing_pct,
                    "Count": series.notna().sum(),
                    "Proportion (%)": 100 * series.notna().sum() / total_rows,
                    group1_label: (
                        f"{(df[groupby_col] == g1).sum():,} "
                        f"({100 * (df[groupby_col] == g1).sum() / total_rows:.{decimal_places}f}%)"
                        if g1 in ct.columns
                        else "0"
                    ),
                    group2_label: (
                        f"{(df[groupby_col] == g2).sum():,} "
                        f"({100 * (df[groupby_col] == g2).sum() / total_rows:.{decimal_places}f}%)"
                        if g2 in ct.columns
                        else "0"
                    ),
                    "_raw_pval": p,
                    "P-value": round(p, decimal_places),
                }
                categorical_parts.append(summary_row)

            else:
                summary_row = {
                    "Variable": col,
                    "Type": "Categorical",
                    "Mean": "",
                    "SD": "",
                    "Median": "",
                    "Min": "",
                    "Max": "",
                    "Mode": mode_val,
                    "Missing (n)": missing_n,
                    "Missing (%)": missing_pct,
                    "Count": series.notna().sum(),
                    "Proportion (%)": 100 * series.notna().sum() / total_rows,
                }
                categorical_parts.append(summary_row)

            if value_counts:
                counts = series.value_counts(dropna=False)
                if max_categories:
                    counts = counts.head(max_categories)
                for cat_val, count in counts.items():
                    label = (
                        f"{col} = {cat_val}"
                        if pd.notna(cat_val)
                        else f"{col} = NaN"
                    )
                    if groupby_col:
                        if pd.isna(cat_val):
                            col_mask = df[col].isna()
                        else:
                            col_mask = df[col] == cat_val
                        g1_mask = col_mask & (df[groupby_col] == g1)
                        g2_mask = col_mask & (df[groupby_col] == g2)
                        g1_count = g1_mask.sum()
                        g2_count = g2_mask.sum()
                        g1_total = (df[groupby_col] == g1).sum()
                        g2_total = (df[groupby_col] == g2).sum()
                        g1_prop = 100 * g1_count / g1_total if g1_total else 0
                        g2_prop = 100 * g2_count / g2_total if g2_total else 0
                        g1_str = f"{g1_count:,} ({g1_prop:.{decimal_places}f}%)"
                        g2_str = f"{g2_count:,} ({g2_prop:.{decimal_places}f}%)"
                        row = {
                            "Variable": label,
                            "Type": "Categorical",
                            "Mean": "",
                            "SD": "",
                            "Median": "",
                            "Min": "",
                            "Max": "",
                            "Mode": mode_val,
                            "Missing (n)": missing_n,
                            "Missing (%)": missing_pct,
                            "Count": count,
                            "Proportion (%)": (
                                100 * count / total_rows
                                if proportion_relative_to_cohort
                                else 100 * count / series.notna().sum()
                            ),
                            group1_label: g1_str,
                            group2_label: g2_str,
                        }
                    else:
                        row = {
                            "Variable": label,
                            "Type": "Categorical",
                            "Mean": "",
                            "SD": "",
                            "Median": "",
                            "Min": "",
                            "Max": "",
                            "Mode": mode_val,
                            "Missing (n)": missing_n,
                            "Missing (%)": missing_pct,
                            "Count": count,
                            "Proportion (%)": (
                                100 * count / total_rows
                                if proportion_relative_to_cohort
                                else 100 * count / series.notna().sum()
                            ),
                        }
                    categorical_parts.append(row)

    if apply_bonferroni or apply_bh_fdr:
        all_pval_keys = []
        all_raw_pvals = []

        for i, row in enumerate(continuous_parts):
            if "_raw_pval" in row:
                all_pval_keys.append(("continuous", i))
                all_raw_pvals.append(row["_raw_pval"])

        for i, row in enumerate(categorical_parts):
            if "_raw_pval" in row:
                all_pval_keys.append(("categorical", i))
                all_raw_pvals.append(row["_raw_pval"])

        if apply_bonferroni:
            corrected = [min(p * len(all_raw_pvals), 1.0) for p in all_raw_pvals]
        elif apply_bh_fdr:
            sorted_indices = np.argsort(all_raw_pvals)
            sorted_pvals = np.array(all_raw_pvals)[sorted_indices]
            n = len(sorted_pvals)
            bh_adjusted = np.empty(n)
            for i in range(n):
                bh_adjusted[i] = sorted_pvals[i] * n / (i + 1)
            bh_adjusted = np.minimum.accumulate(bh_adjusted[::-1])[::-1]
            bh_adjusted = np.clip(bh_adjusted, 0, 1.0)
            corrected = np.empty_like(bh_adjusted)
            corrected[sorted_indices] = bh_adjusted
        else:
            corrected = all_raw_pvals

        for (section, i), p_adj in zip(all_pval_keys, corrected):
            if section == "continuous":
                continuous_parts[i]["P-value"] = p_adj
                del continuous_parts[i]["_raw_pval"]
            else:
                categorical_parts[i]["P-value"] = p_adj
                del categorical_parts[i]["_raw_pval"]

    for row in continuous_parts + categorical_parts:
        row.pop("_raw_pval", None)

    if include_overall:     
        def make_overall(row):
            if row.get("Type") == "Continuous":
                mean = row.get("Mean", "")
                sd = row.get("SD", "")
                if mean != "" and sd != "":
                    return (
                        f"{mean:,.{decimal_places}f} "
                        f"({sd:,.{decimal_places}f})"
                    )
                return ""
            elif row.get("Type") == "Categorical":
                count = row.get("Count", "")
                prop = row.get("Proportion (%)", "")
                if count != "" and prop != "":
                    return f"{int(count):,} ({prop:.{decimal_places}f}%)"
                return ""
            return ""

        overall_continuous = [make_overall(r) for r in continuous_parts]
        overall_categorical = [make_overall(r) for r in categorical_parts]

    
    df_continuous = pd.DataFrame(continuous_parts).replace({np.nan: ""})
    df_categorical = pd.DataFrame(categorical_parts).replace({np.nan: ""})

    def format_numeric_cols(df):
            float_cols = [
                "Mean", "SD", "Median", "Min", "Max", "Mode",
                "Missing (%)", "Proportion (%)", "P-value",
            ]
            int_cols = ["Count", "Missing (n)"]

            def is_numeric_string(x):
                try:
                    return x != "" and float(str(x).replace(",", "")) == float(
                        str(x).replace(",", "")
                    )
                except Exception:
                    return False

            for col in float_cols:
                if col in df.columns:
                    df[col] = df[col].apply(
                        lambda x: (
                            f"{float(str(x).replace(',', '')):,.{decimal_places}f}"
                            if is_numeric_string(x)
                            else "" if pd.isna(x) else x
                        )
                    )

            for col in int_cols:
                if col in df.columns:
                    df[col] = df[col].apply(
                        lambda x: (
                            f"{int(float(str(x).replace(',', ''))):,}"
                            if is_numeric_string(x)
                            else "" if pd.isna(x) else x
                        )
                    )

            return df
    
    df_continuous = format_numeric_cols(df_continuous)
    df_categorical = format_numeric_cols(df_categorical)

    if include_overall:
        if not df_continuous.empty:
            df_continuous.insert(1, "Overall", overall_continuous)
        if not df_categorical.empty:
            df_categorical.insert(1, "Overall", overall_categorical)

    drop_cols = ["Mean", "SD", "Median", "Min", "Max"]
    df_categorical.drop(columns=drop_cols, inplace=True, errors="ignore")

    if drop_columns:
        df_continuous = df_continuous.drop(columns=drop_columns, errors="ignore")
        df_categorical = df_categorical.drop(columns=drop_columns, errors="ignore")

    if drop_variables:
        if not df_continuous.empty and "Variable" in df_continuous.columns:
            df_continuous = df_continuous[
                ~df_continuous["Variable"]
                .astype(str)
                .apply(
                    lambda x: any(
                        x == var or x.startswith(f"{var} =")
                        for var in drop_variables
                    )
                )
            ]
        if not df_categorical.empty and "Variable" in df_categorical.columns:
            df_categorical = df_categorical[
                ~df_categorical["Variable"]
                .astype(str)
                .apply(
                    lambda x: any(
                        x == var or x.startswith(f"{var} =")
                        for var in drop_variables
                    )
                )
            ]

    if export_markdown:
        if not markdown_path:
            markdown_path = "table1.md"
        else:
            markdown_path = str(markdown_path)

        if include_types == "continuous":
            markdown_str = _df_to_markdown(df_continuous)
            with open(markdown_path.replace(".md", "_continuous.md"), "w") as f:
                f.write(markdown_str)
            if return_markdown_only:
                return markdown_str
        elif include_types == "categorical":
            markdown_str = _df_to_markdown(df_categorical)
            with open(markdown_path.replace(".md", "_categorical.md"), "w") as f:
                f.write(markdown_str)
            if return_markdown_only:
                return markdown_str
        else:
            md_cont = _df_to_markdown(df_continuous)
            md_cat = _df_to_markdown(df_categorical)
            with open(markdown_path.replace(".md", "_continuous.md"), "w") as f:
                f.write(md_cont)
            with open(markdown_path.replace(".md", "_categorical.md"), "w") as f:
                f.write(md_cat)
            if return_markdown_only:
                return {"continuous": md_cont, "categorical": md_cat}

    if include_types == "continuous":
        result = df_continuous
    elif include_types == "categorical":
        result = df_categorical
    else:
        result = (
            pd.concat([df_continuous, df_categorical], ignore_index=True)
            if combine
            else (df_continuous, df_categorical)
        )

    if not combine:
        if isinstance(result, tuple):
            result = tuple(r.fillna("") for r in result)
    else:
        result = result.fillna("")

    if return_markdown_only:
        if include_types == "continuous":
            return _df_to_markdown(df_continuous)
        elif include_types == "categorical":
            return _df_to_markdown(df_categorical)
        else:
            return {
                "continuous": _df_to_markdown(df_continuous),
                "categorical": _df_to_markdown(df_categorical),
            }

    if isinstance(result, pd.DataFrame):
        pretty = table1_to_str(result, float_precision=decimal_places)
        return TableWrapper(result, pretty)

    if isinstance(result, tuple):
        cont, cat = result
        pretty_cont = table1_to_str(cont, float_precision=decimal_places)
        pretty_cat = table1_to_str(cat, float_precision=decimal_places)
        return TableWrapper(cont, pretty_cont), TableWrapper(cat, pretty_cat)

    return result

################################################################################
############################## Contingency Table ###############################
################################################################################


class _MissingKey:
    """Stands in for a missing value while grouping and sorting."""

    def __repr__(self) -> str:
        return "<missing>"


_MISSING = _MissingKey()


def _sort_frame(frame: pd.DataFrame, by: List[str], **kwargs) -> pd.DataFrame:
    """Sort by `by`: numbers in numeric order, missing values last, and
    columns of mixed types in text order."""

    def key(s: pd.Series) -> pd.Series:
        if s.dtype != object:
            return s
        return s.map(lambda v: (1, "") if v is _MISSING else (0, v))

    def text_key(s: pd.Series) -> pd.Series:
        return s.map(lambda v: (1, "") if v is _MISSING else (0, str(v)))

    try:
        return frame.sort_values(by=by, key=key, kind="stable", **kwargs)
    except TypeError:
        return frame.sort_values(by=by, key=text_key, kind="stable", **kwargs)


def _independence_test(counts: pd.DataFrame) -> Dict[str, Any]:
    """
    Chi-square test of independence on a two-way table of counts, with
    Cramer's V, expected counts, and adjusted standardized residuals.
    Fisher's exact test replaces the p-value for a 2x2 table with an
    expected count below 5.
    """
    observed = counts.to_numpy(dtype=float)
    n = observed.sum()
    row_tot = observed.sum(axis=1, keepdims=True)
    col_tot = observed.sum(axis=0, keepdims=True)
    expected = row_tot @ col_tot / n
    n_rows, n_cols = observed.shape

    result: Dict[str, Any] = {
        "test": None,
        "statistic": None,
        "dof": None,
        "p_value": None,
        "cramers_v": None,
        "strength": None,
        "odds_ratio": None,
        "n": int(n),
        "n_cells": int(observed.size),
        "cells_expected_below_5": int((expected < 5).sum()),
        "min_expected": float(expected.min()),
        "warning": None,
        "yates_correction": n_rows == 2 and n_cols == 2,
    }

    if n_rows < 2 or n_cols < 2:
        result["warning"] = (
            "Each column needs at least two categories for a test of "
            "independence."
        )
        return {"summary": result, "expected": expected, "residuals": None}

    # Pearson chi-square with scipy's default settings, as in generate_table1:
    # Yates' continuity correction is applied when dof = 1 (a 2x2 table).
    chi2, p, dof, _ = chi2_contingency(observed)
    # Cramer's V is defined on the uncorrected statistic
    chi2_raw = chi2_contingency(observed, correction=False)[0]
    result.update(
        test="chi-square",
        statistic=float(chi2),
        dof=int(dof),
        p_value=float(p),
        cramers_v=float(np.sqrt(chi2_raw / (n * (min(n_rows, n_cols) - 1)))),
    )

    # Adjusted standardized residuals: approximately standard normal under
    # independence, so values beyond about +/-2 mark notable cells
    with np.errstate(divide="ignore", invalid="ignore"):
        residuals = (observed - expected) / np.sqrt(
            expected * (1 - row_tot / n) * (1 - col_tot / n)
        )

    share_low = result["cells_expected_below_5"] / result["n_cells"]
    if n_rows == 2 and n_cols == 2 and result["min_expected"] < 5:
        odds_ratio, p_fisher = fisher_exact(observed)
        result.update(
            test="Fisher's exact", p_value=float(p_fisher), odds_ratio=float(odds_ratio)
        )
    elif result["min_expected"] < 1 or share_low > 0.2:
        result["warning"] = (
            f"{result['cells_expected_below_5']} of {result['n_cells']} cells "
            f"({share_low:.0%}) have an expected count below 5 (smallest "
            f"{result['min_expected']:.2f}), so the chi-square p-value may be "
            "unreliable. Consider combining rare categories."
        )
    # Strength of the association in words, using Cohen's guidelines for
    # Cramer's V, which depend on the smaller table dimension
    result["strength"] = _cramers_v_strength(
        result["cramers_v"], min(n_rows, n_cols) - 1
    )
    return {"summary": result, "expected": expected, "residuals": residuals}


def _cramers_v_strength(v: float, df_star: int) -> str:
    """
    'negligible', 'small', 'medium', or 'large', by Cohen's (1988) guidelines
    for w (0.1, 0.3, 0.5), divided by sqrt(min(rows, columns) - 1) to apply
    them to Cramer's V.
    """
    scale = np.sqrt(max(df_star, 1))
    if v >= 0.5 / scale:
        return "large"
    if v >= 0.3 / scale:
        return "medium"
    if v >= 0.1 / scale:
        return "small"
    return "negligible"


def _format_p(p: float) -> str:
    if p < 0.001:
        return f"< 0.001 ({p:.2e})"
    return f"{p:.3f}"


def _print_independence_summary(
    summary: Dict[str, Any], a: str, b: str, table: pd.DataFrame
) -> None:
    """Plain-language summary of the test printed by contingency_table."""
    title = f"Test of independence: {a} vs {b}"
    print(title)
    print("-" * len(title))
    if summary.get("n_missing_dropped"):
        print(
            f"{summary['n_missing_dropped']:,} rows with a missing value were "
            "left out (include_missing=True keeps them as a category)."
        )
    if summary["test"] is None:
        print(summary["warning"])
        print()
        return

    p = summary["p_value"]
    significant = p < 0.05
    if summary["test"] == "chi-square":
        print(
            f"Chi-square({summary['dof']}) = {summary['statistic']:,.2f}"
            + (" (Yates-corrected)" if summary.get("yates_correction") else "")
            + f", n = {summary['n']:,}"
        )
    else:
        print(
            f"Fisher's exact test (2x2 table with small expected counts), "
            f"odds ratio = {summary['odds_ratio']:.2f}, n = {summary['n']:,}"
        )
    print(
        f"p-value: {_format_p(p)}: "
        + (
            "statistically significant at the 0.05 level. An association this "
            "strong would be unlikely if the two columns were unrelated."
            if significant
            else "not statistically significant at the 0.05 level. The data "
            "are consistent with the two columns being unrelated."
        )
    )
    print(
        f"Cramer's V: {summary['cramers_v']:.3f} ({summary['strength']} "
        "association; 0 = none, 1 = perfect)"
    )
    if significant and summary["strength"] in ("negligible", "small"):
        print(
            "Note: with large samples, even weak associations are "
            "statistically significant. Judge importance by Cramer's V and "
            "the residuals."
        )

    body = table.iloc[:-1]
    residuals = body["Adj. Residual"]
    if residuals.notna().any():
        # Largest absolute residual; on a tie (as in any two-level column),
        # prefer the positive one, which reads as "more than expected"
        order = pd.DataFrame(
            {"abs": residuals.abs(), "value": residuals}
        ).sort_values(["abs", "value"], ascending=False)
        top = body.loc[order.index[0]]
        direction = "more" if top["Adj. Residual"] > 0 else "fewer"
        print(
            f"Largest departure: {a} = {top[a]}, {b} = {top[b]} "
            f"({int(top['Total']):,} observed vs {top['Expected']:,.1f} "
            f"expected, {direction} than if unrelated; adjusted residual "
            f"{top['Adj. Residual']:+.2f})"
        )
    if summary["warning"]:
        print(f"Warning: {summary['warning']}")
    print()


def contingency_table(
    df: pd.DataFrame,
    cols: Optional[Union[str, List[str]]] = None,
    sort_by: int = 0,
    test: bool = False,
    missing_label: str = "Missing",
    include_missing: bool = False,
    verbose: bool = True,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, Any]]]:
    """
    Create a contingency table from one or more columns in a DataFrame, with
    options to sort the results and, for two columns, to test whether they
    are associated.

    Parameters:
    -----------
    df : pandas.DataFrame
        The DataFrame containing the data to analyze.

    cols : str or list of str, optional
        The name of a single column (as a string) or a list of column names
        for multiple columns. At least one column must be provided.

    sort_by : int, optional (default=0)
        Sorting option for the results:
        - 0: by the column group(s) in `cols` (numbers in numeric order,
          missing values last)
        - 1: by the 'Total' column, in descending order
        - 2: by the absolute adjusted residual, in descending order, so the
          combinations that depart most from independence come first
          (requires `test=True`)

    test : bool, optional (default=False)
        For exactly two columns, run a chi-square test of independence and
        return its results together with the table. The table gains:
        - 'Expected': the count expected if the two columns were independent
        - 'Adj. Residual': the adjusted standardized residual,
          (observed - expected) / sqrt(expected * (1 - row share) *
          (1 - column share)). It is approximately standard normal under
          independence, so values beyond about +/-2 mark combinations that
          occur more (positive) or less (negative) often than independence
          predicts.
        Combinations that never occur are added with a Total of 0, because
        they are part of the test. Rows with a missing value in either
        column are left out of the table and the test, unless
        `include_missing=True`.

        The chi-square test uses scipy's defaults, the same as
        `generate_table1`: Yates' continuity correction is applied to a 2x2
        table, and Cramer's V is computed from the uncorrected statistic. For a 2x2
        table with an expected count below 5, the p-value comes from Fisher's
        exact test instead. With large samples almost any association is
        statistically significant, so read Cramer's V (0 = no association,
        1 = perfect association) and the residuals, not only the p-value.

    missing_label : str, optional (default="Missing")
        Label shown for missing values in the grouping columns.

    include_missing : bool, optional (default=False)
        Only used with `test=True`. If False, rows with a missing value in
        either column are dropped before the table is built and the test is
        run, as `generate_table1` does; the number dropped is reported in the
        results ("n_missing_dropped") and the printed summary. If True,
        missing values are kept and tested as their own category, labeled
        with `missing_label`.

    verbose : bool, optional (default=True)
        With `test=True`, print a plain-language summary of the test: the
        p-value and whether it is statistically significant at the 0.05
        level, Cramer's V with a strength label (negligible, small, medium,
        or large, by Cohen's guidelines), the combination that departs most
        from independence, and any warning about small expected counts.
        Set to False to only return the results.

    Returns:
    --------
    pandas.DataFrame, or (pandas.DataFrame, dict) when `test=True`
        A DataFrame containing the contingency table with the specified
        columns, a 'Total' column representing the count of occurrences, and
        a 'Percentage' column representing the percentage of the total count.
        The last row holds the overall totals.

        With `test=True`, also a dict with keys: "test" ("chi-square" or
        "Fisher's exact"), "statistic", "dof", "p_value", "cramers_v",
        "odds_ratio" (Fisher's exact only), "strength" (Cramer's V in words),
        "n", "n_missing_dropped", "yates_correction", "n_cells",
        "cells_expected_below_5", "min_expected", and "warning" (None, or a
        message when the expected counts are too small for the chi-square
        approximation).

    Raises:
    -------
    ValueError
        If no columns are specified in `cols`, if `sort_by` is not 0, 1, or 2,
        if `sort_by=2` is used without `test=True`, or if `test=True` is used
        with a number of columns other than two.

    """

    # Ensure at least one column is specified
    if not cols or (isinstance(cols, list) and not cols):
        raise ValueError("At least one DataFrame column must be specified.")

    # Convert single column to list
    if isinstance(cols, str):
        cols = [cols]
    cols = list(cols)

    if sort_by not in [0, 1, 2]:
        raise ValueError("`sort_by` must be 0, 1, or 2.")
    if sort_by == 2 and not test:
        raise ValueError("`sort_by=2` sorts by residuals and requires `test=True`.")
    if test and len(cols) != 2:
        raise ValueError(
            "`test=True` needs exactly two columns: a test of independence "
            "compares one column with another."
        )

    # For the test, drop rows with a missing value in either column unless
    # they are to be tested as their own category (generate_table1 drops them)
    n_missing_dropped = 0
    if test and not include_missing:
        complete = df[cols].notna().all(axis=1)
        n_missing_dropped = int((~complete).sum())
        if n_missing_dropped:
            df = df.loc[complete, cols]

    # Work on the requested columns only (no copy of the whole DataFrame).
    # Missing values become a placeholder so they group as their own
    # category; only columns that have missing values are converted.
    data = pd.DataFrame(
        {
            c: (
                df[c].astype(object).where(df[c].notna(), _MISSING)
                if df[c].isna().any()
                else df[c]
            )
            for c in cols
        },
        index=df.index,
    )
    n_rows = len(data)

    cont_df = data.groupby(cols, observed=True, sort=False).size().reset_index(
        name="Total"
    )

    summary = None
    if test:
        a, b = cols
        counts = cont_df.set_index(cols)["Total"].unstack(fill_value=0)
        stats = _independence_test(counts)
        summary = stats["summary"]
        summary["n_missing_dropped"] = n_missing_dropped
        # Long format with every combination, including those never observed
        index = pd.MultiIndex.from_product([counts.index, counts.columns], names=cols)
        residuals = stats["residuals"]
        cont_df = pd.DataFrame(
            {
                "Total": counts.to_numpy().ravel(),
                "Expected": stats["expected"].ravel(),
                "Adj. Residual": (
                    residuals.ravel()
                    if residuals is not None
                    else np.full(counts.size, np.nan)
                ),
            },
            index=index,
        ).reset_index()

    # Calculate the percentage
    cont_df["Percentage"] = 100 * cont_df["Total"] / n_rows if n_rows else 0.0

    # Sort values based on provided sort_by parameter
    if sort_by == 0:
        cont_df = _sort_frame(cont_df, cols)
    elif sort_by == 1:
        cont_df = cont_df.sort_values(by="Total", ascending=False, kind="stable")
    else:
        cont_df = cont_df.assign(_abs=cont_df["Adj. Residual"].abs())
        cont_df = cont_df.sort_values(
            by="_abs", ascending=False, kind="stable", na_position="last"
        ).drop(columns="_abs")

    # Labels: missing values get `missing_label`; all labels shown as text
    for col in cols:
        cont_df[col] = cont_df[col].map(
            lambda v: missing_label if v is _MISSING else str(v)
        )

    # Results for all groups
    total_row = {
        **{col: "" for col in cols},
        "Total": cont_df["Total"].sum(),
        "Percentage": cont_df["Percentage"].sum(),
    }
    if test:
        total_row["Expected"] = cont_df["Expected"].sum()
        total_row["Adj. Residual"] = np.nan

    order = cols + ["Total"] + (["Expected", "Adj. Residual"] if test else []) + [
        "Percentage"
    ]
    c_table = pd.concat(
        [cont_df[order], pd.DataFrame([total_row])[order]], ignore_index=True
    )

    # Round for display
    c_table["Percentage"] = c_table["Percentage"].round(2)
    if test:
        c_table["Expected"] = c_table["Expected"].round(2)
        c_table["Adj. Residual"] = c_table["Adj. Residual"].round(2)
        if verbose:
            _print_independence_summary(summary, cols[0], cols[1], c_table)
        return c_table, summary
    return c_table


################################################################################
############################## Highlight DF Tables #############################
################################################################################


def highlight_columns(
    df: pd.DataFrame,
    columns: List[str],
    color: str = "yellow",
) -> "pd.io.formats.style.Styler":
    """
    Highlight specific columns in a DataFrame with a specified background color.

    Parameters:
    -----------
    df : pandas.DataFrame
        The DataFrame to be styled.
    columns : list of str
        List of column names to be highlighted.
    color : str, optional
        The background color to be applied for highlighting (default is "yellow").

    Returns:
    --------
    pandas.io.formats.style.Styler
        A Styler object with the specified columns highlighted.
    """

    def highlight(s):
        return [
            f"background-color: {color}" if col in columns else "" for col in s.index
        ]

    return df.style.apply(highlight, axis=1)


################################################################################
############################## Group_by Imputer ################################
################################################################################


def groupby_imputer(
    df: pd.DataFrame,
    impute_col: str,
    by: Union[List[str], str],
    stat: str = "mean",
    fallback: Union[str, float, int] = "global",
    as_new_col: bool = True,
    new_col_name: Optional[str] = None,
):
    """
    Impute missing values in `target` using group-level statistics from `by`.

    - impute_col: column with nulls (e.g. "age")
    - by: one or more categorical columns to group on (e.g. ["sex", "education"])
    - stat: "mean", "median", "min", "max"
    - fallback: what to use if a group has no non-null target
        - "global" -> use overall stat of `target`
        - a number -> use that number
    - as_new_col: if True, don't overwrite; create a new column
    """
    if isinstance(by, str):
        by = [by]

    df_out = df.copy()

    # 1) compute group-level stats
    if stat == "mean":
        grp = df_out.groupby(by)[impute_col].mean()
    elif stat == "median":
        grp = df_out.groupby(by)[impute_col].median()
    elif stat == "min":
        grp = df_out.groupby(by)[impute_col].min()
    elif stat == "max":
        grp = df_out.groupby(by)[impute_col].max()
    else:
        raise ValueError("stat must be one of: mean, median, min, max")

    # 2) attach back to df
    # this gives you a column with group-level value for every row
    df_out["_grp_stat"] = df_out[by].merge(
        grp.rename("_grp_stat"), left_on=by, right_index=True, how="left"
    )["_grp_stat"]

    # 3) compute fallback
    if fallback == "global":
        if stat == "mean":
            fb_val = df_out[impute_col].mean()
        elif stat == "median":
            fb_val = df_out[impute_col].median()
        elif stat == "min":
            fb_val = df_out[impute_col].min()
        elif stat == "max":
            fb_val = df_out[impute_col].max()
    else:
        fb_val = fallback

    # 4) build final series
    if as_new_col:
        out_col = new_col_name or f"{impute_col}_{stat}_imputed"
        df_out[out_col] = df_out[impute_col]
    else:
        out_col = impute_col

    # where target is null → use group stat → if still null → fallback
    df_out.loc[df_out[out_col].isna(), out_col] = df_out.loc[
        df_out[out_col].isna(), "_grp_stat"
    ]
    df_out.loc[df_out[out_col].isna(), out_col] = fb_val

    # clean up helper
    df_out = df_out.drop(columns=["_grp_stat"])

    return df_out


################################################################################
######################### Delete Inactive Dataframes ###########################
################################################################################

# ---------------------------------------------
# optional imports for del_inactive_dataframes
# ---------------------------------------------
try:
    import psutil  # optional, for process memory
except Exception:  # pragma: no cover
    psutil = None

try:
    from rich.console import Console  # type: ignore[import-not-found]
    from rich.table import Table  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    Console = None
    Table = None


def _get_active_ipython():
    """Return the running IPython shell, or None outside IPython/Jupyter."""
    try:
        from IPython import get_ipython  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        return get_ipython()
    except Exception:  # pragma: no cover
        return None


def _is_ipython_cache_name(name: str) -> bool:
    """`_`, `__`, `___`, and `_<number>` are IPython output-cache names."""
    return name in {"_", "__", "___"} or (name.startswith("_") and name[1:].isdigit())


def _df_mem_mb(obj: Any) -> Optional[float]:
    try:
        return int(obj.memory_usage(deep=True).sum()) / (1024**2)
    except Exception:
        return None


def _data_roots(obj: Any) -> List[Any]:
    """
    The arrays that actually hold a pandas object's data: for each internal
    block, the root array its values are a view of. Several pandas objects
    (a DataFrame, a Series taken from it, a display cache's copy) can share
    these, so the data stays in memory until all of them are gone.
    """
    roots: List[Any] = []
    if isinstance(obj, np.ndarray):
        blocks_values = [obj]
    else:
        try:
            blocks_values = [getattr(b, "values", None) for b in obj._mgr.blocks]
        except Exception:
            return roots
    for v in blocks_values:
        if v is None:
            continue
        if not isinstance(v, np.ndarray):
            # Extension arrays (for example Categorical) keep a NumPy array inside
            inner = getattr(v, "_ndarray", None)
            if not isinstance(inner, np.ndarray):
                inner = getattr(v, "_codes", None)
            if isinstance(inner, np.ndarray):
                v = inner
        if isinstance(v, np.ndarray):
            while isinstance(v.base, np.ndarray):
                v = v.base
        roots.append(v)
    return roots


def _shares_data(obj: Any, root_ids: set) -> bool:
    """True if `obj` (DataFrame, Series, or array) holds any of `root_ids`."""
    if not root_ids or not isinstance(obj, (pd.DataFrame, pd.Series, np.ndarray)):
        return False
    return any(id(r) in root_ids for r in _data_roots(obj))


# Google Colab keeps the most recently displayed DataFrame for its
# "Convert this dataframe to an interactive table" button. The module is only
# read if Colab has already loaded it; it is never imported here.
_COLAB_TABLE_MODULE = "google.colab._interactive_table_hint_button"
_COLAB_TABLE_ATTR = "_last_noninteractive_df"
_COLAB_TABLE_REASON = "Google Colab interactive table button (last displayed DataFrame)"


def _colab_table_registry() -> Optional[Dict[Any, Any]]:
    module = sys.modules.get(_COLAB_TABLE_MODULE)
    registry = getattr(module, _COLAB_TABLE_ATTR, None) if module else None
    return registry if isinstance(registry, dict) else None


# ---------------------------------------------
# DataFrame creation tracking (IPython/Jupyter)
# ---------------------------------------------
# id(DataFrame) -> {"created": datetime or None, "cell": int or None, "ref": weakref}
_DF_CREATED: Dict[int, Dict[str, Any]] = {}
_TRACK_STATE: Dict[str, Any] = {"shell": None, "callback": None}


def _forget_when_freed(key: int):
    def _drop(ref):
        entry = _DF_CREATED.get(key)
        if entry is not None and entry["ref"] is ref:
            _DF_CREATED.pop(key, None)

    return _drop


def _stamp_dataframes(
    ns: Dict[str, Any], cell: Optional[int], created: Optional[datetime]
) -> None:
    """Record DataFrames in `ns` that have not been seen before."""
    for name, obj in list(ns.items()):
        if not isinstance(obj, pd.DataFrame) or _is_ipython_cache_name(name):
            continue
        key = id(obj)
        entry = _DF_CREATED.get(key)
        if entry is not None and entry["ref"]() is obj:
            continue
        try:
            ref = weakref.ref(obj, _forget_when_freed(key))
        except TypeError:  # pragma: no cover
            continue
        _DF_CREATED[key] = {"created": created, "cell": cell, "ref": ref}


def track_dataframes(enable: bool = True) -> bool:
    """
    Record when each DataFrame is created in a notebook session.

    Call once near the top of a notebook (Jupyter, JupyterLab, VS Code, or
    Google Colab). After every cell, any new DataFrame is stamped with the
    time and the cell number that created it. `del_inactive_dataframes` then
    shows a "Created" column, so you can see which DataFrames are oldest and
    may have already served their purpose.

    DataFrames that already exist when tracking starts are not stamped with a
    time; `del_inactive_dataframes` falls back to the cell that last assigned
    them, found in the notebook's input history.

    Parameters
    ----------
    enable : bool, default True
        True to start tracking, False to stop.

    Returns
    -------
    bool
        True if tracking is active, False otherwise. Tracking needs IPython;
        in a plain Python script it is not available and a warning is issued.
    """
    old_shell, old_cb = _TRACK_STATE["shell"], _TRACK_STATE["callback"]
    if old_shell is not None and old_cb is not None:
        try:
            old_shell.events.unregister("post_run_cell", old_cb)
        except ValueError:  # pragma: no cover
            pass
    _TRACK_STATE.update(shell=None, callback=None)

    if not enable:
        return False

    shell = _get_active_ipython()
    if shell is None:
        warnings.warn(
            "track_dataframes() needs IPython or Jupyter (including Google "
            "Colab). Creation times are not available in plain Python scripts.",
            stacklevel=2,
        )
        return False

    # Existing DataFrames: mark as seen, without a creation time
    _stamp_dataframes(shell.user_ns, cell=None, created=None)

    def _on_post_run_cell(result=None):
        _stamp_dataframes(
            shell.user_ns,
            cell=getattr(result, "execution_count", None),
            created=datetime.now(),
        )

    shell.events.register("post_run_cell", _on_post_run_cell)
    _TRACK_STATE.update(shell=shell, callback=_on_post_run_cell)
    return True


def _cell_from_history(name: str, inputs: List[str]) -> Optional[int]:
    """Number of the most recent input cell that assigns `name`, if any."""
    pattern = re.compile(
        r"(?m)^[ \t]*(?:[A-Za-z_]\w*[ \t]*,[ \t]*)*"
        + re.escape(name)
        + r"[ \t]*(?:,[ \t]*[A-Za-z_]\w*[ \t]*)*=(?!=)"
    )
    for i in range(len(inputs) - 1, 0, -1):
        if isinstance(inputs[i], str) and pattern.search(inputs[i]):
            return i
    return None


# ---------------------------------------------
# Column type savings estimate
# ---------------------------------------------
def _int_dtype_for(mn: Any, mx: Any) -> Optional[str]:
    """
    Smallest signed integer dtype that holds [mn, mx]. Unsigned types are not
    suggested: subtraction in them wraps around silently (5 - 10 -> 251).
    """
    for name in ("int8", "int16", "int32"):
        info = np.iinfo(name)
        if info.min <= mn and mx <= info.max:
            return name
    return None


def _all_whole_numbers(values: np.ndarray, chunk: int = 1_000_000) -> bool:
    """True if every value is a whole number, checked in chunks so the
    temporary arrays stay small even for very large columns."""
    for start in range(0, len(values), chunk):
        part = values[start : start + chunk]
        if not np.all(np.mod(part, 1) == 0):
            return False
    return True


def _estimate_dtype_savings(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Estimate per-column memory savings from cheaper dtypes, without converting
    anything (a trial conversion would itself need extra memory).

    - Text/object columns with at most 50% unique values -> "category"
    - Integers -> the smallest integer type that holds their range
    - Floats that hold only whole numbers and no missing values -> integer
    - Other float64 -> float32, flagged as lossy (about 7 significant digits)
    """
    rows: List[Dict[str, Any]] = []
    n = len(df)
    if n == 0:
        return rows
    try:
        usage = df.memory_usage(deep=True, index=False)
    except Exception:
        return rows

    for pos, col in enumerate(df.columns):
        s = df.iloc[:, pos]
        dt = s.dtype
        current = int(usage.iloc[pos])
        to, est, lossy = None, None, False
        try:
            if isinstance(dt, pd.CategoricalDtype):
                continue
            if dt == object or pd.api.types.is_string_dtype(dt):
                n_unique = s.nunique(dropna=True)
                if n_unique == 0 or n_unique / n > 0.5:
                    continue
                uniques = pd.Series(s.dropna().unique())
                code_size = 1 if n_unique < 128 else 2 if n_unique < 32768 else 4
                est = int(uniques.memory_usage(deep=True, index=False)) + n * code_size
                to = "category"
            elif pd.api.types.is_bool_dtype(dt):
                continue
            elif dt.kind in "iu" and dt.itemsize > 1:
                to = _int_dtype_for(s.min(), s.max())
                if to is None or np.dtype(to).itemsize >= dt.itemsize:
                    continue
                est = n * np.dtype(to).itemsize
            elif dt.kind == "f" and dt.itemsize == 8:
                values = s.to_numpy()
                if not s.isna().any() and _all_whole_numbers(values):
                    to = _int_dtype_for(values.min(), values.max())
                if to is None:
                    to, lossy = "float32", True
                est = n * np.dtype(to).itemsize
            else:
                continue
        except Exception:
            continue
        saves = current - est
        if saves <= 0:
            continue
        rows.append(
            {
                "column": col,
                "from": str(dt),
                "to": to,
                "current_mb": current / (1024**2),
                "estimated_mb": est / (1024**2),
                "saves_mb": saves / (1024**2),
                "lossy": lossy,
            }
        )
    return rows


def del_inactive_dataframes(
    dfs_to_keep: Union[str, Iterable[str]],
    del_dataframes: bool = False,
    namespace: Optional[Dict[str, Any]] = None,
    include_ipython_cache: bool = False,
    dry_run: bool = False,
    run_gc: bool = True,
    track_memory: bool = False,
    memory_mode: str = "dataframes",
    suggest_dtypes: bool = False,
    sort_by: str = "created",
    guess_created: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Delete inactive pandas DataFrames from a namespace to help reduce memory usage,
    while keeping only the DataFrames named in `dfs_to_keep`.

    Works the same way in plain Python scripts, the IPython terminal, and notebook
    kernels (Jupyter, JupyterLab, VS Code, Google Colab):

    - With `namespace=None`, it inspects the namespace of the code that called it
      (your notebook or script), so `namespace=globals()` is optional.
    - In notebooks, it can also clear IPython's output cache (`Out`, `_14`, `_`,
      `__`, `___`), which keeps displayed DataFrames alive after their variables
      are deleted.
    - After deleting, it checks whether each DataFrame was actually freed and, if
      not, reports what still references it.
    - In notebooks, it shows when each DataFrame was created (with
      `track_dataframes()`) or the cell that last assigned it, so older
      DataFrames that have served their purpose are easy to spot.
    - It can estimate how much memory cheaper column types would save in the
      DataFrames you keep (`suggest_dtypes=True`).
    - It uses Rich for tables when available and falls back to plain text.

    Parameters
    ----------
    dfs_to_keep : str or Iterable[str]
        Name or names of DataFrame variables to keep. Anything not in this list may
        be deleted if `del_dataframes=True`.

    del_dataframes : bool, default False
        If True, delete DataFrames not listed in `dfs_to_keep`.
        If False, do not delete anything (list and report only).

    namespace : dict or None, default None
        The namespace dictionary to inspect and optionally modify.
        - If None, uses the globals of the calling code (the notebook or script
          that called this function).
        - Pass a custom dict when you manage DataFrames in a container (for
          example, `frames`).

        Mental model:
        - A namespace is simply a dictionary mapping variable names (strings) to
          objects. This function searches that dictionary for pandas DataFrames
          and, if requested, deletes them by removing their names.

        Important note about functions:
        - Variables local to a function cannot be deleted this way, and modifying
          `locals()` is not guaranteed to have any effect. Inside functions, store
          DataFrames in a dict and pass that dict as `namespace`.

    include_ipython_cache : bool, default False
        If True, treat IPython output-cache references to DataFrames (`_`, `__`,
        `___`, `_<number>`, and the matching `Out` entries) as deletable, so the
        memory they hold can be released. In Google Colab, this also releases
        the copy Colab keeps of the last displayed DataFrame for its
        "interactive table" button. Only applies to the notebook's own
        namespace; has no effect in plain Python.
        If False, these names are ignored. A DataFrame that stays alive only
        because the cache holds it is reported under "still referenced".

    dry_run : bool, default False
        If True, compute and display what would be deleted, but do not delete
        anything. Works with or without `del_dataframes=True`.

    run_gc : bool, default True
        If True and deletions occur, call `gc.collect()` afterward.

    track_memory : bool, default False
        If True, report each DataFrame's size and memory before and after.
        Sizes use pandas `memory_usage(deep=True)`, which can be slow for very
        large text columns. Each object is counted once, even if several names
        refer to it.

    memory_mode : {"dataframes", "all"}, default "dataframes"
        Controls which memory metrics are reported:
        - "dataframes": DataFrame memory only.
        - "all": also process RSS and the system's available RAM (requires
          `psutil`). Available RAM is the headroom left before a session runs out
          of memory. RSS may not decrease immediately, because the operating
          system does not always reclaim freed memory right away.

    suggest_dtypes : bool, default False
        If True, estimate the memory saved by cheaper column types in the
        DataFrames that remain (or all active DataFrames when nothing is
        deleted). Nothing is converted. Suggestions:
        - text columns with at most 50% unique values -> "category"
        - integers -> the smallest signed integer type that holds their range
        - whole-number floats with no missing values -> integer
        - other float64 -> float32, marked lossy (about 7 significant digits)
        Smaller integer types store the same values, but arithmetic whose
        result exceeds the type's range overflows silently (for example,
        int8 holds up to 127, so 90 * 2 in int8 is -76).
        Lossless suggestions are returned per DataFrame as a mapping you can
        apply one column at a time, which keeps the extra memory needed during
        conversion to a single column:

            for col, dtype in summary["dtype_suggestions"]["df"].items():
                df[col] = df[col].astype(dtype)

    sort_by : {"created", "size", "name"}, default "created"
        Order of the active DataFrames table. "created" lists the oldest first
        (by cell number, then time); DataFrames with no creation information go
        last. "size" lists the largest first and needs `track_memory=True`.
        The returned "active" list is always alphabetical.

    guess_created : bool, default True
        For DataFrames that `track_dataframes()` did not record (because it was
        not called, or the DataFrame existed before it was), guess the creation
        cell from the notebook's input history: the most recent cell with a line
        that assigns the name (for example `df = ...`). Guesses are shown as
        "cell N (guess)", with a note under the table. They can be wrong when
        the DataFrame was created inside a function or loop, or under another
        name. Set to False to show "unknown" instead of guessing. Has no effect
        outside a notebook, where there is no input history.

    verbose : bool, default True
        If True, print results (Rich tables if available, otherwise plain text).
        If False, do not print anything and only return the summary dictionary.

    Returns
    -------
    dict
        Summary dictionary with:
        - "active": sorted list of DataFrame names found before deletion
        - "to_delete": sorted list of DataFrame names marked for deletion
        - "deleted": sorted list of DataFrame names actually deleted
        - "freed": sorted list of deleted names whose DataFrame was released
        - "still_referenced": {deleted name: [what still references it]} for
          DataFrames that are still in memory after deletion
        - "remaining": sorted list of DataFrame names remaining after deletion
        - "sizes_mb": {name: MB} for active DataFrames when track_memory=True
        - "created": {name: {"created": ISO timestamp or None, "cell": int or
          None, "source": "tracked", "history", or None}} for active DataFrames
        - "dtype_savings": list of per-column estimates when suggest_dtypes=True
          (dataframe, column, from, to, current_mb, estimated_mb, saves_mb, lossy)
        - "dtype_suggestions": {dataframe name: {column: dtype}} with the
          lossless suggestions only
        - "colab_released": {"entries": count, "freed": bool or None, "mb":
          size or None} for Google Colab's copy of the last displayed
          DataFrame, released when include_ipython_cache=True
        - "used_rich": bool indicating whether Rich output was used
        - "memory": dict with DataFrame memory (and optional RSS and available
          RAM) when track_memory=True
    """

    if memory_mode not in {"dataframes", "all"}:
        raise ValueError("memory_mode must be one of: 'dataframes', 'all'")
    if sort_by not in {"created", "size", "name"}:
        raise ValueError("sort_by must be one of: 'created', 'size', 'name'")

    # Resolve the namespace: the caller's globals unless one was passed.
    if namespace is None:
        frame = inspect.currentframe()
        caller = frame.f_back if frame is not None else None
        ns = caller.f_globals if caller is not None else globals()
        del frame, caller
    else:
        ns = namespace

    used_rich = Console is not None and Table is not None

    # Normalize keep list
    if isinstance(dfs_to_keep, str):
        keep = {dfs_to_keep}
    else:
        keep = set(dfs_to_keep or [])

    # IPython output cache, only when ns is the running shell's own namespace
    shell = _get_active_ipython()
    in_shell_ns = shell is not None and getattr(shell, "user_ns", None) is ns
    out_cache = ns.get("_oh") if in_shell_ns else None
    if not isinstance(out_cache, dict):
        out_cache = None
    displayhook = getattr(shell, "displayhook", None) if in_shell_ns else None

    def counted(name: str) -> bool:
        return include_ipython_cache or not _is_ipython_cache_name(name)

    def df_names(namespace_dict: Dict[str, Any]) -> List[str]:
        return sorted(
            name
            for name, obj in list(namespace_dict.items())
            if isinstance(obj, pd.DataFrame) and counted(name)
        )

    def total_df_mb(namespace_dict: Dict[str, Any]) -> float:
        seen = {}
        for name in df_names(namespace_dict):
            obj = namespace_dict[name]
            if id(obj) not in seen:
                seen[id(obj)] = _df_mem_mb(obj) or 0.0
        return float(sum(seen.values()))

    def get_process_mem_mb() -> Optional[float]:
        if psutil is None:
            return None
        try:
            return psutil.Process(os.getpid()).memory_info().rss / (1024**2)
        except Exception:
            return None

    def get_available_mb() -> Optional[float]:
        if psutil is None:
            return None
        try:
            return psutil.virtual_memory().available / (1024**2)
        except Exception:
            return None

    def describe_referrers(obj: Any) -> List[str]:
        reasons = [f"variable '{n}'" for n, v in list(ns.items()) if v is obj]
        if out_cache is not None:
            reasons += [
                f"IPython output cache Out[{k}]"
                for k, v in list(out_cache.items())
                if v is obj
            ]
        if displayhook is not None:
            for attr in ("_", "__", "___"):
                if getattr(displayhook, attr, None) is obj:
                    reasons.append(f"IPython display hook ({attr})")
                    break
            last = getattr(shell, "last_execution_result", None)
            if last is not None and getattr(last, "result", None) is obj:
                reasons.append("IPython previous cell result")
        # Colab's entry is usually a separate DataFrame sharing obj's data
        registry = _colab_table_registry()
        if registry is not None:
            obj_roots = {id(r) for r in _data_roots(obj)}
            if any(
                v is obj or _shares_data(v, obj_roots)
                for v in list(registry.values())
            ):
                reasons.append(_COLAB_TABLE_REASON)
        if not reasons:
            reasons.append("another object (for example a list, dict, or attribute)")
        return reasons

    def describe_data_holders(live: set) -> List[str]:
        """The DataFrame is gone, but its data is still shared by something."""
        reasons = []
        for n, v in list(ns.items()):
            if _shares_data(v, live):
                reasons.append(f"variable '{n}' (shares its data)")
        if out_cache is not None:
            reasons += [
                f"IPython output cache Out[{k}] (shares its data)"
                for k, v in list(out_cache.items())
                if _shares_data(v, live)
            ]
        registry = _colab_table_registry()
        if registry is not None and any(
            _shares_data(v, live) for v in list(registry.values())
        ):
            reasons.append(_COLAB_TABLE_REASON)
        if not reasons:
            reasons.append(
                "another object that shares its data (for example a view or a cache)"
            )
        return reasons

    # Memory snapshot before
    want_rss = memory_mode == "all"
    mem_before_proc = get_process_mem_mb() if (track_memory and want_rss) else None
    mem_before_avail = get_available_mb() if (track_memory and want_rss) else None
    mem_before_df = total_df_mb(ns) if track_memory else None

    # Collect active DataFrames
    active_names = df_names(ns)
    sizes_mb: Dict[str, Optional[float]] = {}
    if track_memory:
        size_by_id: Dict[int, Optional[float]] = {}
        for name in active_names:
            obj = ns[name]
            if id(obj) not in size_by_id:
                size_by_id[id(obj)] = _df_mem_mb(obj)
            sizes_mb[name] = size_by_id[id(obj)]
        obj = None  # do not keep the last DataFrame alive

    # When each DataFrame was created: a tracked stamp if available, otherwise
    # the notebook cell that last assigned the name
    inputs = ns.get("_ih") if in_shell_ns else None
    if not isinstance(inputs, list):
        inputs = None
    created_info: Dict[str, Dict[str, Any]] = {}
    for name in active_names:
        entry = _DF_CREATED.get(id(ns[name]))
        if (
            entry is not None
            and entry["ref"]() is ns[name]
            and entry["created"] is not None
        ):
            created_info[name] = {
                "created": entry["created"].isoformat(sep=" ", timespec="seconds"),
                "cell": entry["cell"],
                "source": "tracked",
            }
        else:
            cell = (
                _cell_from_history(name, inputs)
                if (inputs and guess_created)
                else None
            )
            created_info[name] = {
                "created": None,
                "cell": cell,
                "source": "history" if cell is not None else None,
            }
    entry = None
    show_created = any(i["source"] is not None for i in created_info.values())
    guess_note = (
        "Cells marked (guess) are the last notebook cell that assigned the "
        "name, and can be wrong if the DataFrame was created inside a function "
        "or loop or renamed. Call track_dataframes() at the top of the notebook "
        "for exact times, or pass guess_created=False to skip guessing."
        if any(i["source"] == "history" for i in created_info.values())
        else None
    )

    # Determine deletions (planned for a real run or a dry run)
    plan = del_dataframes or dry_run
    to_delete = sorted(name for name in active_names if plan and name not in keep)

    # Perform deletions
    deleted: List[str] = []
    freed: List[str] = []
    still_referenced: Dict[str, List[str]] = {}
    freed_mb = 0.0

    ran_deletion = del_dataframes and not dry_run

    # Weak references let us check afterward whether each object, and the
    # arrays holding its data, were freed without keeping them alive.
    # Checking the data matters: another object (a view, a Series taken from
    # the DataFrame, a display cache) can keep the data alive after the
    # DataFrame object itself is gone.
    refs: Dict[int, Any] = {}
    root_refs: Dict[int, List[Any]] = {}
    names_by_id: Dict[int, List[str]] = {}
    size_by_obj: Dict[int, Optional[float]] = {}

    def live_root_ids(key: Optional[int] = None) -> set:
        keys = [key] if key is not None else list(root_refs)
        return {
            id(r()) for k in keys for r in root_refs.get(k, []) if r() is not None
        }

    if ran_deletion and to_delete:
        for name in to_delete:
            obj = ns[name]
            key = id(obj)
            names_by_id.setdefault(key, []).append(name)
            if key not in refs:
                try:
                    refs[key] = weakref.ref(obj)
                except TypeError:  # pragma: no cover
                    refs[key] = None
                root_refs[key] = []
                for root in _data_roots(obj):
                    try:
                        root_refs[key].append(weakref.ref(root))
                    except TypeError:
                        pass
                root = None
                size_by_obj[key] = sizes_mb.get(name) if track_memory else None
        obj = None

        for name in to_delete:
            if name in ns:
                ns.pop(name, None)
                deleted.append(name)

        # Release the output cache's hidden references to the deleted objects
        if include_ipython_cache and in_shell_ns:
            if out_cache is not None:
                for k in [k for k, v in out_cache.items() if id(v) in names_by_id]:
                    out_cache.pop(k, None)
            # IPython keeps its own copies of the cache names in user_ns_hidden
            hidden = getattr(shell, "user_ns_hidden", None)
            if isinstance(hidden, dict):
                for k in [
                    k
                    for k, v in hidden.items()
                    if _is_ipython_cache_name(k) and id(v) in names_by_id
                ]:
                    hidden.pop(k, None)
            if displayhook is not None:
                for attr in ("_", "__", "___"):
                    if id(getattr(displayhook, attr, None)) in names_by_id:
                        setattr(displayhook, attr, "")
            # The previous cell's result object also holds its output value
            last = getattr(shell, "last_execution_result", None)
            if last is not None and id(getattr(last, "result", None)) in names_by_id:
                last.result = None
            last = None

    # Google Colab keeps the last displayed DataFrame for its "interactive
    # table" button, as a separate object that shares the data. Like the
    # output cache, release it, unless it shares data with a DataFrame that
    # is kept (releasing it then would free nothing).
    colab_released: Dict[str, Any] = {"entries": 0, "freed": None, "mb": None}
    colab_refs: List[Any] = []
    colab_mb = 0.0
    if ran_deletion and include_ipython_cache and in_shell_ns:
        registry = _colab_table_registry()
        if registry:
            kept_roots = set()
            for n in df_names(ns):
                kept_roots |= {id(r) for r in _data_roots(ns[n])}
            deleted_roots = live_root_ids()
            for k, v in list(registry.items()):
                if _shares_data(v, kept_roots):
                    continue
                # Count its size only if it is not the data of a DataFrame
                # deleted in this call (that size is already counted)
                if track_memory and not _shares_data(v, deleted_roots):
                    colab_mb += _df_mem_mb(v) or 0.0
                for root in _data_roots(v):
                    try:
                        colab_refs.append(weakref.ref(root))
                    except TypeError:
                        pass
                root = None
                registry.pop(k, None)
                colab_released["entries"] += 1
            v = None
        registry = None

    if run_gc and (deleted or colab_released["entries"]):
        gc.collect()

    for key, names in names_by_id.items():
        ref = refs.get(key)
        alive = ref() if ref is not None else None
        data_alive = live_root_ids(key)
        if ref is not None and alive is None and not data_alive:
            freed.extend(names)
            freed_mb += size_by_obj.get(key) or 0.0
        else:
            if alive is not None:
                reasons = describe_referrers(alive)
            elif data_alive:
                reasons = describe_data_holders(data_alive)
            else:
                reasons = ["unknown (object does not support weak references)"]
            for name in names:
                still_referenced[name] = reasons
        alive = None

    if colab_released["entries"]:
        colab_released["freed"] = all(r() is None for r in colab_refs)
        if track_memory:
            colab_released["mb"] = colab_mb
            if colab_released["freed"]:
                freed_mb += colab_mb

    deleted = sorted(deleted)
    freed = sorted(freed)

    # Remaining
    remaining = df_names(ns) if plan else []

    # Memory snapshot after (before the dtype estimate, whose temporary work
    # would otherwise inflate the "after" readings)
    mem_after_proc = get_process_mem_mb() if (track_memory and want_rss) else None
    mem_after_avail = get_available_mb() if (track_memory and want_rss) else None
    mem_after_df = total_df_mb(ns) if track_memory else None

    # Column type savings for the DataFrames that are kept
    dtype_savings: List[Dict[str, Any]] = []
    dtype_suggestions: Dict[str, Dict[Any, str]] = {}
    if suggest_dtypes:
        seen_ids = set()
        for name in remaining if plan else active_names:
            target = ns.get(name)
            if not isinstance(target, pd.DataFrame) or id(target) in seen_ids:
                continue
            seen_ids.add(id(target))
            for row in _estimate_dtype_savings(target):
                row = dict(row, dataframe=name)
                dtype_savings.append(row)
                if not row["lossy"]:
                    dtype_suggestions.setdefault(name, {})[row["column"]] = row["to"]
        target = None
        dtype_savings.sort(key=lambda r: -r["saves_mb"])
    lossless_mb = sum(r["saves_mb"] for r in dtype_savings if not r["lossy"])
    lossy_mb = sum(r["saves_mb"] for r in dtype_savings if r["lossy"])
    # Display at most 15 rows, skipping columns whose savings round to zero
    shown_dtype_rows = [r for r in dtype_savings if r["saves_mb"] >= 0.05][:15]

    memory = None
    if track_memory:

        def _delta(b, a):
            return None if (b is None or a is None) else (a - b)

        memory = {
            "dataframes_mb": {
                "before": mem_before_df,
                "after": mem_after_df,
                "delta": _delta(mem_before_df, mem_after_df),
            },
            "freed_mb": freed_mb,
            "mode": memory_mode,
        }
        if want_rss:
            memory["process_mb"] = {
                "before": mem_before_proc,
                "after": mem_after_proc,
                "delta": _delta(mem_before_proc, mem_after_proc),
            }
            memory["available_mb"] = {
                "before": mem_before_avail,
                "after": mem_after_avail,
                "delta": _delta(mem_before_avail, mem_after_avail),
            }

    # Output helpers
    def fmt_size(name: str) -> str:
        mb = sizes_mb.get(name)
        return "n/a" if mb is None else f"{mb:,.1f}"

    def fmt_created(name: str) -> str:
        info = created_info.get(name, {})
        if info.get("source") == "tracked":
            cell = info.get("cell")
            return info["created"] + (f" (cell {cell})" if cell is not None else "")
        if info.get("source") == "history":
            return f"cell {info['cell']} (guess)"
        return "unknown"

    def ordered_active() -> List[str]:
        order = sort_by
        if order == "created" and not show_created:
            order = "size"  # no creation information (for example, a script)
        if order == "size" and track_memory:
            return sorted(active_names, key=lambda n: -(sizes_mb.get(n) or 0.0))
        if order == "created":

            def created_key(n: str):
                info = created_info[n]
                cell = info["cell"]
                return (
                    info["source"] is None,
                    cell if cell is not None else 0,
                    info["created"] or "",
                    n,
                )

            return sorted(active_names, key=created_key)
        return active_names

    def memory_rows(mem: Dict[str, Any]):
        rows = []
        if mem.get("mode") == "all":
            if "process_mb" in mem:
                rows.append(("Process RSS", mem["process_mb"]))
            if "available_mb" in mem:
                rows.append(("Available RAM", mem["available_mb"]))
        rows.append(("DataFrames in namespace", mem["dataframes_mb"]))
        return rows

    def make_rich_table(
        title: str, names: Iterable[str], color: str, sizes=False, created=False
    ):
        table = Table(title=title)
        table.add_column("DataFrame Name", justify="left", style=color, no_wrap=True)
        if sizes:
            table.add_column("Size (MB)", justify="right")
        if created:
            table.add_column("Created", no_wrap=True)
        for n in names:
            cells = [n]
            if sizes:
                cells.append(fmt_size(n))
            if created:
                cells.append(fmt_created(n))
            table.add_row(*cells)
        return table

    def dtype_footer() -> List[str]:
        lines = []
        if len(shown_dtype_rows) < len(dtype_savings):
            lines.append(
                f"Showing {len(shown_dtype_rows)} of {len(dtype_savings)} columns "
                "(the largest savings); all are in the returned 'dtype_savings'."
            )
        total = f"Estimated savings: {lossless_mb:,.1f} MB without losing information"
        if lossy_mb > 0:
            total += f", plus {lossy_mb:,.1f} MB more with float32 (lossy)"
        lines.append(total + ".")
        if dtype_suggestions:
            name = next(iter(dtype_suggestions))
            lines.append(
                "Apply one column at a time to limit extra memory, for example: "
                f"for col, dtype in summary['dtype_suggestions']['{name}'].items(): "
                f"{name}[col] = {name}[col].astype(dtype)"
            )
        return lines

    def fmt_to(row: Dict[str, Any]) -> str:
        return f"{row['to']} (lossy)" if row["lossy"] else row["to"]

    def make_rich_dtype_table():
        table = Table(title="Column Type Savings (estimated)")
        for label, justify in [
            ("DataFrame", "left"),
            ("Column", "left"),
            ("From", "left"),
            ("To", "left"),
            ("Now (MB)", "right"),
            ("After (MB)", "right"),
            ("Saves (MB)", "right"),
        ]:
            table.add_column(label, justify=justify)
        for r in shown_dtype_rows:
            table.add_row(
                r["dataframe"],
                str(r["column"]),
                r["from"],
                fmt_to(r),
                f"{r['current_mb']:,.1f}",
                f"{r['estimated_mb']:,.1f}",
                f"{r['saves_mb']:,.1f}",
            )
        return table

    def make_rich_still_table():
        table = Table(title="Deleted But Still in Memory")
        table.add_column("DataFrame Name", style="yellow", no_wrap=True)
        table.add_column("Still referenced by")
        for n in sorted(still_referenced):
            table.add_row(n, "; ".join(still_referenced[n]))
        return table

    def make_rich_memory_table(mem: Dict[str, Any]):
        table = Table(title="Memory Usage (MB)")
        table.add_column("Metric", no_wrap=True)
        table.add_column("Before", justify="right")
        table.add_column("After", justify="right")
        table.add_column("Delta", justify="right")
        for label, payload in memory_rows(mem):
            b, a, d = payload["before"], payload["after"], payload["delta"]
            if b is None or a is None or d is None:
                table.add_row(label, "n/a", "n/a", "n/a")
            else:
                table.add_row(label, f"{b:,.1f}", f"{a:,.1f}", f"{d:+,.1f}")
        return table

    def colab_line() -> str:
        state = "freed" if colab_released["freed"] else "its data is still held elsewhere"
        # No size when its data belonged to a DataFrame deleted in this call:
        # that size is already counted there
        size = (
            f", {colab_released['mb']:,.1f} MB"
            if colab_released["mb"] and colab_released["freed"]
            else ""
        )
        return (
            "Released Google Colab's copy of the last displayed DataFrame "
            f"({state}{size})."
        )

    def freed_message(mb: float) -> str:
        return (
            f"Freed by Python (confirmed): {mb:,.1f} MB. Python can reuse this "
            "memory right away; the operating system may not show it in Process "
            "RSS or Available RAM until later."
        )

    def plain_rule(title: str) -> None:
        print("\n" + "=" * len(title))
        print(title)
        print("=" * len(title))

    def plain_list(
        title: str, names: Iterable[str], sizes=False, created=False
    ) -> None:
        print(title)
        names = list(names)
        if not names:
            print("  (none)")
            return
        for n in names:
            extras = []
            if sizes:
                extras.append(f"{fmt_size(n)} MB")
            if created:
                extras.append(f"created {fmt_created(n)}")
            print(f"  - {n} ({', '.join(extras)})" if extras else f"  - {n}")

    def plain_dtype_block() -> None:
        plain_rule("Column Type Savings (estimated)")
        if not dtype_savings:
            print("No cheaper column types found.")
            return
        for r in shown_dtype_rows:
            print(
                f"  - {r['dataframe']}.{r['column']}: {r['from']} -> {fmt_to(r)}, "
                f"{r['current_mb']:,.1f} -> {r['estimated_mb']:,.1f} MB "
                f"(saves {r['saves_mb']:,.1f})"
            )
        for line in dtype_footer():
            print(line)

    def plain_memory_block(mem: Dict[str, Any]) -> None:
        plain_rule("Memory Usage (MB)")
        for label, payload in memory_rows(mem):
            b, a, d = payload["before"], payload["after"], payload["delta"]
            if b is None or a is None or d is None:
                print(f"{label}: (unavailable)")
            else:
                print(f"{label}: {b:,.1f} -> {a:,.1f} ({d:+,.1f})")
        if deleted or colab_released["entries"]:
            print(freed_message(mem["freed_mb"]))

    if verbose:
        if used_rich:
            console = Console()
            console.rule("[bold cyan]Active DataFrames[/bold cyan]")
            console.print(
                make_rich_table(
                    "Current Active DataFrames",
                    ordered_active(),
                    "magenta",
                    sizes=track_memory,
                    created=show_created,
                )
            )
            if guess_note:
                console.print(
                    guess_note, style="dim", soft_wrap=True, markup=False,
                    highlight=False,
                )
            if plan:
                console.rule("[bold yellow]Planned Deletions[/bold yellow]")
                if to_delete:
                    console.print(
                        make_rich_table(
                            "DataFrames Marked for Deletion", to_delete, "yellow"
                        )
                    )
                else:
                    console.print("[dim]No DataFrames match deletion criteria.[/dim]")
                if not ran_deletion:
                    console.print(
                        "[dim]Dry run enabled. No DataFrames were deleted.[/dim]"
                    )
                else:
                    console.rule("[bold red]Deleted DataFrames[/bold red]")
                    if deleted:
                        console.print(
                            make_rich_table("Deleted DataFrames", deleted, "red")
                        )
                    else:
                        console.print("[dim]No DataFrames were deleted.[/dim]")
                    if colab_released["entries"]:
                        console.print(colab_line(), markup=False, highlight=False)
                    if still_referenced:
                        console.print(make_rich_still_table())
                        if not include_ipython_cache and any(
                            "IPython" in r or "Colab" in r
                            for rs in still_referenced.values()
                            for r in rs
                        ):
                            console.print(
                                "[dim]Rerun with include_ipython_cache=True to "
                                "release DataFrames held by the notebook's display "
                                "caches.[/dim]"
                            )
                console.rule("[bold green]Remaining DataFrames[/bold green]")
                console.print(
                    make_rich_table("Remaining Active DataFrames", remaining, "green")
                )
            if track_memory and memory is not None:
                console.rule("[bold blue]Memory[/bold blue]")
                console.print(make_rich_memory_table(memory))
                if deleted or colab_released["entries"]:
                    console.print(
                        freed_message(memory["freed_mb"]),
                        soft_wrap=True,
                        markup=False,
                        highlight=False,
                    )
            if suggest_dtypes:
                console.rule("[bold magenta]Column Types[/bold magenta]")
                if dtype_savings:
                    console.print(make_rich_dtype_table())
                    for line in dtype_footer():
                        # markup=False: keep "[col]" in the code hint literal
                        console.print(
                            line, soft_wrap=True, markup=False, highlight=False
                        )
                else:
                    console.print("[dim]No cheaper column types found.[/dim]")
        else:
            plain_rule("Active DataFrames")
            plain_list(
                "Current Active DataFrames:",
                ordered_active(),
                sizes=track_memory,
                created=show_created,
            )
            if guess_note:
                print(guess_note)
            if plan:
                plain_rule("Planned Deletions")
                plain_list("DataFrames Marked for Deletion:", to_delete)
                if not ran_deletion:
                    print("Dry run enabled. No DataFrames were deleted.")
                else:
                    plain_rule("Deleted DataFrames")
                    plain_list("Deleted DataFrames:", deleted)
                    if colab_released["entries"]:
                        print(colab_line())
                    if still_referenced:
                        print("Deleted but still in memory:")
                        for n in sorted(still_referenced):
                            print(f"  - {n}: {'; '.join(still_referenced[n])}")
                plain_rule("Remaining DataFrames")
                plain_list("Remaining Active DataFrames:", remaining)
            if track_memory and memory is not None:
                plain_memory_block(memory)
            if suggest_dtypes:
                plain_dtype_block()

    return {
        "active": active_names,
        "to_delete": to_delete,
        "deleted": deleted,
        "freed": freed,
        "still_referenced": still_referenced,
        "remaining": remaining,
        "sizes_mb": sizes_mb,
        "created": created_info,
        "dtype_savings": dtype_savings,
        "dtype_suggestions": dtype_suggestions,
        "colab_released": colab_released,
        "used_rich": used_rich,
        "memory": memory,
    }


################################################################################
############################## Outlier Detection ###############################
################################################################################

def detect_outliers(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    method: str = "iqr",
    threshold: float = 1.5,
    contamination: float = 0.05,
    return_mask: bool = False,
    return_bounds: bool = False,
    flag_col: Optional[str] = None,
    groupby: Optional[str] = None,
    verbose: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Detect outliers in numeric columns of a DataFrame using IQR, Z-score,
    or Isolation Forest methods.

    Parameters:
    -----------
    df : pandas.DataFrame
        The DataFrame to analyze for outliers.

    features : list of str, optional
        List of numeric column names to check for outliers. If None, all
        numeric columns are used.

    method : str, optional (default="iqr")
        Outlier detection method. Options are:
        - ``"iqr"``: flags values beyond ``threshold * IQR`` from Q1/Q3.
        - ``"zscore"``: flags values whose absolute Z-score exceeds
          ``threshold``.
        - ``"isoforest"``: uses sklearn's IsolationForest with
          ``contamination`` as the expected outlier fraction.

    threshold : float, optional (default=1.5)
        For ``"iqr"``: the IQR multiplier (e.g. 1.5 for standard Tukey
        fences, 3.0 for extreme outliers).
        For ``"zscore"``: the absolute Z-score cutoff (e.g. 3.0).
        Ignored when ``method="isoforest"``.

    contamination : float, optional (default=0.05)
        Expected proportion of outliers in the dataset. Only used when
        ``method="isoforest"``. Must be between 0 and 0.5.

    return_mask : bool, optional (default=False)
        If True, also returns a boolean DataFrame of the same shape as the
        input (restricted to `features`) where ``True`` indicates an outlier.

    return_bounds : bool, optional (default=False)
        If True, also returns a dictionary mapping each feature name to a
        ``(lower_bound, upper_bound)`` tuple. Bounds are ``"N/A"`` when
        ``method="isoforest"``. The bounds dict can be passed directly to
        ``data_doctor()`` as ``lower_cutoff`` / ``upper_cutoff`` inputs for
        feature-level treatment.

    flag_col : str or None, optional (default=None)
        If provided, adds a boolean column with this name to ``df`` that is
        ``True`` for any row where at least one feature is an outlier.
        The DataFrame is modified in place.

    groupby : str or None, optional (default=None)
        If provided, outlier detection is performed within each group of this
        column rather than across the full dataset. Useful when distributions
        differ meaningfully between groups (e.g. by diagnosis, age group).

    verbose : bool, optional (default=False)
        If True, prints a formatted ASCII summary report to the console
        showing each feature's outlier count, percentage, and bounds —
        similar to the report style used in ``data_doctor()``.

    Returns:
    --------
    summary : pd.DataFrame
        A summary DataFrame with columns:
        ``Variable``, ``Outlier (n)``, ``Outlier (%)``,
        ``Lower Bound``, ``Upper Bound``.
        When ``method="isoforest"``, bounds are shown as ``N/A``.

    mask : pd.DataFrame
        Boolean outlier mask, only returned when ``return_mask=True``.

    bounds : dict
        Dictionary mapping feature names to ``(lower_bound, upper_bound)``
        tuples, only returned when ``return_bounds=True``.

    Raises:
    -------
    ValueError
        If ``method`` is not one of ``"iqr"``, ``"zscore"``, or
        ``"isoforest"``.

    ValueError
        If ``threshold`` is not a positive number.

    ValueError
        If ``contamination`` is not between 0 and 0.5.

    ValueError
        If ``groupby`` column is not found in the DataFrame.

    ValueError
        If none of the specified ``features`` are numeric.

    Notes:
    ------
    - Rows with NaN in a feature are excluded from outlier calculation for
      that feature and are never flagged as outliers.
    - When ``groupby`` is specified, IQR and Z-score bounds are computed
      per group; IsolationForest is fit per group.
    - ``flag_col`` marks a row as an outlier if *any* feature is flagged,
      making it easy to filter the full outlier set with
      ``df[df[flag_col]]``.
    - Use the ``Lower Bound`` and ``Upper Bound`` values from the summary
      or the ``bounds`` dict directly as ``lower_cutoff`` / ``upper_cutoff``
      inputs to ``data_doctor()`` for feature-level transformation and
      treatment.
    """

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    valid_methods = ["iqr", "zscore", "isoforest"]
    if method not in valid_methods:
        raise ValueError(
            f"Invalid `method` '{method}'. Choose from {valid_methods}."
        )

    if threshold <= 0:
        raise ValueError("`threshold` must be a positive number.")

    if not (0 < contamination <= 0.5):
        raise ValueError("`contamination` must be between 0 and 0.5.")

    if groupby is not None and groupby not in df.columns:
        raise ValueError(
            f"`groupby` column '{groupby}' not found in DataFrame."
        )

    # ------------------------------------------------------------------
    # Resolve features
    # ------------------------------------------------------------------
    if features is None:
        features = df.select_dtypes(include="number").columns.tolist()
        if groupby in features:
            features.remove(groupby)
    else:
        features = [
            f for f in features
            if f in df.columns and pd.api.types.is_numeric_dtype(df[f])
        ]

    if not features:
        raise ValueError(
            "No numeric features found. Ensure `features` contains "
            "numeric columns present in the DataFrame."
        )

    # ------------------------------------------------------------------
    # Build boolean outlier mask (same index as df)
    # ------------------------------------------------------------------
    mask = pd.DataFrame(False, index=df.index, columns=features)

    # Store bounds for the summary
    bounds: Dict[str, Tuple] = {}

    if method == "isoforest":
        from sklearn.ensemble import IsolationForest

        if groupby is None:
            clean = df[features].dropna()
            iso = IsolationForest(contamination=contamination, random_state=0)
            preds = iso.fit_predict(clean)
            outlier_idx = clean.index[preds == -1]
            for feat in features:
                mask.loc[outlier_idx, feat] = True
                bounds[feat] = ("N/A", "N/A")
        else:
            for grp, grp_df in df.groupby(groupby, observed=True):
                clean = grp_df[features].dropna()
                if len(clean) < 2:
                    continue
                iso = IsolationForest(contamination=contamination, random_state=0)
                preds = iso.fit_predict(clean)
                outlier_idx = clean.index[preds == -1]
                for feat in features:
                    mask.loc[outlier_idx, feat] = True
            for feat in features:
                bounds[feat] = ("N/A", "N/A")

    else:
        for feat in features:
            series = df[feat].dropna()

            if groupby is None:
                if method == "iqr":
                    low_mask, high_mask, lower, upper = _flag_iqr(series, threshold)
                else:
                    low_mask, high_mask, lower, upper = _flag_zscore(series, threshold)
                outlier_idx = series[low_mask | high_mask].index
                mask.loc[outlier_idx, feat] = True
                bounds[feat] = (round(lower, 4), round(upper, 4))

            else:
                all_lower, all_upper = [], []
                for grp, grp_df in df.groupby(groupby, observed=True):
                    grp_series = grp_df[feat].dropna()
                    if len(grp_series) < 2:
                        continue
                    if method == "iqr":
                        low_m, high_m, lower, upper = _flag_iqr(grp_series, threshold)
                    else:
                        low_m, high_m, lower, upper = _flag_zscore(grp_series, threshold)
                    outlier_idx = grp_series[low_m | high_m].index
                    mask.loc[outlier_idx, feat] = True
                    all_lower.append(lower)
                    all_upper.append(upper)
                bounds[feat] = (
                    round(min(all_lower), 4) if all_lower else np.nan,
                    round(max(all_upper), 4) if all_upper else np.nan,
                )

    # ------------------------------------------------------------------
    # Add flag column to df if requested
    # ------------------------------------------------------------------
    if flag_col is not None:
        df[flag_col] = mask.any(axis=1)

    # ------------------------------------------------------------------
    # Build summary DataFrame
    # ------------------------------------------------------------------
    total = len(df)
    summary_rows = []
    for feat in features:
        n_outliers = mask[feat].sum()
        pct = round(100 * n_outliers / total, 2)
        lower_b, upper_b = bounds[feat]
        summary_rows.append(
            {
                "Variable": feat,
                "Outlier (n)": int(n_outliers),
                "Outlier (%)": pct,
                "Lower Bound": lower_b,
                "Upper Bound": upper_b,
            }
        )

    summary = pd.DataFrame(summary_rows).sort_values(
        "Outlier (%)", ascending=False
    ).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Verbose ASCII report
    # ------------------------------------------------------------------
    if verbose:
        method_label = {
            "iqr": f"IQR (threshold={threshold})",
            "zscore": f"Z-Score (threshold={threshold})",
            "isoforest": (
                f"Isolation Forest "
                f"(contamination={contamination})"
            ),
        }[method]

        # Column widths — fixed so header and data rows always align
        c0, c1, c2, c3, c4 = 22, 12, 12, 14, 14
        # Top info table value col spans remaining cols + separators
        info_key_w = c0
        info_val_w = c1 + c2 + c3 + c4 + 9
        total_width = c0 + c1 + c2 + c3 + c4 + 14

        sep = (
            f"+{'-'*(c0+2)}+{'-'*(c1+2)}"
            f"+{'-'*(c2+2)}+{'-'*(c3+2)}+{'-'*(c4+2)}+"
        )

        print(
            "OUTLIER DETECTION SUMMARY REPORT".center(total_width)
        )
        print(f"+{'-'*(info_key_w+2)}+{'-'*(info_val_w+2)}+")
        print(
            f"| {'Method':<{info_key_w}} "
            f"| {method_label:<{info_val_w}} |"
        )
        print(
            f"| {'Total rows':<{info_key_w}} "
            f"| {total:<{info_val_w},} |"
        )
        if groupby:
            print(
                f"| {'Grouped by':<{info_key_w}} "
                f"| {groupby:<{info_val_w}} |"
            )
        print(sep)
        print(
            f"| {'Variable':<{c0}} | {'Outlier (n)':>{c1}} | "
            f"{'Outlier (%)':>{c2}} | "
            f"{'Lower Bound':>{c3}} | {'Upper Bound':>{c4}} |"
        )
        print(sep)
        for _, row in summary.iterrows():
            lb = (
                f"{row['Lower Bound']}"
                if row['Lower Bound'] == "N/A"
                else f"{row['Lower Bound']:,.4f}"
            )
            ub = (
                f"{row['Upper Bound']}"
                if row['Upper Bound'] == "N/A"
                else f"{row['Upper Bound']:,.4f}"
            )
            print(
                f"| {str(row['Variable']):<{c0}} "
                f"| {row['Outlier (n)']:>{c1},} | "
                f"{row['Outlier (%)']:>{c2}.2f} | "
                f"{lb:>{c3}} | {ub:>{c4}} |"
            )
        print(sep)
        total_flagged = mask.any(axis=1).sum()
        print(
            f"\nTotal flagged rows (any feature): "
            f"{total_flagged:,} "
            f"({100 * total_flagged / total:.2f}%)"
        )

    # ------------------------------------------------------------------
    # Return
    # ------------------------------------------------------------------
    returns = [summary]
    if return_mask:
        returns.append(mask)
    if return_bounds:
        returns.append(bounds)

    # When verbose=True and no structured returns are requested, suppress
    # auto-display in Jupyter by returning None — the ASCII report is sufficient
    if verbose and not (return_mask or return_bounds):
        return None

    if len(returns) == 1:
        return returns[0]
    return tuple(returns)

################################################################################
############################## Normality Tests #################################
################################################################################

def normality_tests(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    alpha: float = 0.05,
    tests: Optional[List[str]] = None,
    decimal_places: int = 6,
) -> pd.DataFrame:
    """
    Run batch normality tests across numeric columns of a DataFrame.

    Applies Shapiro-Wilk, D'Agostino K², and/or Anderson-Darling tests
    to each specified feature and returns a summary DataFrame with test
    statistics, p-values, and a pass/fail determination at the given
    significance level.

    Parameters:
    -----------
    df : pandas.DataFrame
        The DataFrame to analyze.

    features : list of str, optional
        List of numeric column names to test. If ``None``, all numeric
        columns are used.

    alpha : float, optional (default=0.05)
        Significance level for the pass/fail determination. A feature
        is considered normally distributed (``True``) if the p-value
        exceeds ``alpha``. For Anderson-Darling, the test statistic is
        compared to the critical value at the significance level closest
        to ``alpha``.

    tests : list of str, optional
        List of tests to run. Options are ``"shapiro"``,
        ``"dagostino"``, and ``"anderson"``. Defaults to all three if
        not specified.

    decimal_places : int, optional (default=6)
        Number of decimal places to round the ``Statistic`` and
        ``P-value`` columns in the returned summary DataFrame.

    Returns:
    --------
    pd.DataFrame
        A summary DataFrame with columns:
        ``Variable``, ``Test``, ``Statistic``, ``P-value``,
        ``Normal``.

        - ``P-value`` for Anderson-Darling is interpolated from
          pre-calculated tables when scipy >= 1.17 is installed.
          On older scipy versions, ``"-"`` is shown and pass/fail is
          determined by comparing the statistic against the critical
          value at ``alpha``.
        - ``Normal`` is ``True`` if the feature passes the normality
          test at the given ``alpha``, ``False`` otherwise.

    Raises:
    -------
    ValueError
        If ``alpha`` is not between 0 and 1.

    ValueError
        If any value in ``tests`` is not one of ``"shapiro"``,
        ``"dagostino"``, or ``"anderson"``.

    ValueError
        If no numeric features are found.

    Notes:
    ------
    - Shapiro-Wilk is most reliable for small samples (n < 5,000).
      For larger samples it tends to reject normality even for
      distributions that are approximately normal.
    - D'Agostino K² is better suited for larger samples and tests
      for skewness and kurtosis jointly.
    - Anderson-Darling does not produce a p-value. Pass/fail is
      determined by comparing the test statistic against the critical
      value at the significance level closest to ``alpha`` from the
      set ``[15%, 10%, 5%, 2.5%, 1%]``.
    - NaN values are dropped per feature before testing.
    - Results are sorted by ``Variable`` then ``Test`` for readability.
    """

    from scipy import stats as _stats

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    valid_tests = ["shapiro", "dagostino", "anderson"]

    if tests is None:
        tests = valid_tests

    invalid = [t for t in tests if t not in valid_tests]
    if invalid:
        raise ValueError(
            f"Invalid test(s) {invalid}. "
            f"Choose from {valid_tests}."
        )

    if not (0 < alpha < 1):
        raise ValueError("`alpha` must be between 0 and 1.")

    # ------------------------------------------------------------------
    # Resolve features
    # ------------------------------------------------------------------
    if features is None:
        features = df.select_dtypes(include="number").columns.tolist()
    else:
        features = [
            f for f in features
            if f in df.columns and pd.api.types.is_numeric_dtype(df[f])
        ]

    if not features:
        raise ValueError(
            "No numeric features found. Ensure `features` contains "
            "numeric columns present in the DataFrame."
        )

    # Anderson-Darling significance levels available from scipy
    _anderson_sig_levels = [0.15, 0.10, 0.05, 0.025, 0.01]

    def _closest_anderson_idx(alpha):
        """Return index of the significance level closest to alpha."""
        return min(
            range(len(_anderson_sig_levels)),
            key=lambda i: abs(_anderson_sig_levels[i] - alpha),
        )

    # ------------------------------------------------------------------
    # Run tests
    # ------------------------------------------------------------------
    rows = []

    for feat in features:
        series = df[feat].dropna().values

        if "shapiro" in tests:
            if len(series) < 3:
                rows.append({
                    "Variable": feat,
                    "Test": "Shapiro-Wilk",
                    "Statistic": np.nan,
                    "P-value": np.nan,
                    "Normal": np.nan,
                })
            elif len(series) > 5000:
                # Shapiro-Wilk is unreliable for n > 5,000 — skip it
                rows.append({
                    "Variable": feat,
                    "Test": "Shapiro-Wilk",
                    "Statistic": "-",
                    "P-value": "-",
                    "Normal": "-",
                })
            else:
                stat, p = _stats.shapiro(series)
                normal = bool(p > alpha)
                rows.append({
                    "Variable": feat,
                    "Test": "Shapiro-Wilk",
                    "Statistic": round(stat, decimal_places),
                    "P-value": round(p, decimal_places),
                    "Normal": normal,
                })

        if "dagostino" in tests:
            if len(series) < 8:
                stat, p, normal = np.nan, np.nan, np.nan
            else:
                stat, p = _stats.normaltest(series)
                normal = bool(p > alpha)
            rows.append({
                "Variable": feat,
                "Test": "D'Agostino K²",
                "Statistic": round(stat, decimal_places) if not np.isnan(stat) else np.nan,
                "P-value": round(p, decimal_places) if not np.isnan(p) else np.nan,
                "Normal": normal,
            })

        if "anderson" in tests:
            if len(series) < 3:
                rows.append({
                    "Variable": feat,
                    "Test": "Anderson-Darling",
                    "Statistic": np.nan,
                    "P-value": "-",
                    "Normal": "-",
                })
            else:
                # scipy >= 1.17 supports method="interpolate" which
                # returns a p-value and silences the FutureWarning.
                # Fall back to critical value comparison on older scipy.
                try:
                    result = _stats.anderson(
                        series,
                        dist="norm",
                        method="interpolate",
                    )
                    p_ad = round(float(result.pvalue), decimal_places)
                    normal = bool(p_ad > alpha)
                except TypeError:
                    result = _stats.anderson(series, dist="norm")
                    idx = _closest_anderson_idx(alpha)
                    critical_val = result.critical_values[idx]
                    normal = bool(result.statistic < critical_val)
                    p_ad = "-"
                rows.append({
                    "Variable": feat,
                    "Test": "Anderson-Darling",
                    "Statistic": round(
                        result.statistic, decimal_places
                    ),
                    "P-value": p_ad,
                    "Normal": normal,
                })

    summary = (
        pd.DataFrame(rows)
        .sort_values(["Variable", "Test"])
        .reset_index(drop=True)
    )

    # Notify user if any features were too large for Shapiro-Wilk
    shapiro_skipped = summary[
        (summary["Test"] == "Shapiro-Wilk") & (summary["Statistic"] == "-")
    ]["Variable"].tolist()
    if shapiro_skipped:
        skipped_str = ", ".join(shapiro_skipped)
        print(
            f"\nNote: Shapiro-Wilk was skipped for: {skipped_str}"
        )
        print("Reason: n > 5,000. The test is unreliable at large n")
        print("— even trivial deviations cause rejection.")
        print("Use D'Agostino K\u00b2 or Anderson-Darling instead.")
        print()

    return summary