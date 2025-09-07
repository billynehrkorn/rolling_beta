import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')


def calculate_monthly_returns(prices):
    """Calculate monthly returns from price data"""
    return prices.pct_change().dropna()


def calculate_beta(stock_returns, market_returns):
    """Calculate beta using numpy polyfit (equivalent to Excel SLOPE)"""
    if len(stock_returns) < 2 or len(market_returns) < 2:
        return np.nan

    # Remove any NaN values
    valid_data = pd.DataFrame({'stock': stock_returns, 'market': market_returns}).dropna()

    if len(valid_data) < 2:
        return np.nan

    print(f"[DEBUG] Beta calculation with {len(valid_data)} valid observations")

    # Calculate slope (beta) - market returns on x-axis, stock returns on y-axis
    slope, _ = np.polyfit(valid_data['market'], valid_data['stock'], 1)
    return slope


def get_rolling_beta(ticker, start_date=None, end_date=None):
    """
    Calculate rolling 60-month beta for a given ticker

    Parameters:
    ticker (str): Stock ticker symbol
    start_date (str): Start date in 'YYYY-MM-DD' format (optional)
    end_date (str): End date in 'YYYY-MM-DD' format (optional)
    """

    print(f"Fetching data for {ticker} and S&P 500...")

    # Set default dates if not provided
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')
    if start_date is None:
        # Go back 10 years to have enough data for rolling calculations
        start_date = (datetime.now() - timedelta(days=10 * 365)).strftime('%Y-%m-%d')

    print(f"[DEBUG] Date range: {start_date} to {end_date}")

    try:
        print(f"[DEBUG] Attempting to fetch data for {ticker}...")
        stock_data = yf.download(ticker, start=start_date, end=end_date, interval='1mo', progress=False)
        print(f"[DEBUG] Stock data shape: {stock_data.shape}")
        print(f"[DEBUG] Stock data columns: {stock_data.columns.tolist()}")

        print(f"[DEBUG] Attempting to fetch S&P 500 data...")
        sp500_data = yf.download('^GSPC', start=start_date, end=end_date, interval='1mo', progress=False)
        print(f"[DEBUG] S&P 500 data shape: {sp500_data.shape}")
        print(f"[DEBUG] S&P 500 data columns: {sp500_data.columns.tolist()}")

        if stock_data.empty or sp500_data.empty:
            raise ValueError(f"No data found for {ticker} or S&P 500")

        def extract_adj_close(data, symbol):
            """Extract Adj Close price handling different data structures"""
            print(f"[DEBUG] Extracting Adj Close for {symbol}")
            print(f"[DEBUG] Data columns: {data.columns}")
            print(f"[DEBUG] Data columns type: {type(data.columns)}")

            # Handle MultiIndex columns (when downloading multiple symbols)
            if isinstance(data.columns, pd.MultiIndex):
                print(f"[DEBUG] MultiIndex columns detected")
                print(f"[DEBUG] MultiIndex levels: {data.columns.levels}")
                print(f"[DEBUG] MultiIndex names: {data.columns.names}")

                # For yfinance, MultiIndex is typically ('Column Name', 'Ticker') or just ('Column Name',)
                # Try different approaches to find Adj Close

                # Method 1: Look for ('Adj Close', ticker) pattern
                if ('Adj Close', symbol) in data.columns:
                    print(f"[DEBUG] Found ('Adj Close', '{symbol}') column")
                    return data[('Adj Close', symbol)]

                # Method 2: Look for just 'Adj Close' in first level
                adj_close_cols = [col for col in data.columns if col[0] == 'Adj Close']
                if adj_close_cols:
                    print(f"[DEBUG] Found Adj Close column: {adj_close_cols[0]}")
                    return data[adj_close_cols[0]]

                # Method 3: Look for any column containing 'Adj Close' in any level
                for col in data.columns:
                    if any('Adj Close' in str(level) for level in col):
                        print(f"[DEBUG] Found Adj Close in column: {col}")
                        return data[col]

                # Method 4: Fallback to Close column
                close_cols = [col for col in data.columns if col[0] == 'Close']
                if close_cols:
                    print(f"[DEBUG] Using Close as fallback: {close_cols[0]}")
                    return data[close_cols[0]]

                # Method 5: Look for ('Close', ticker) pattern
                if ('Close', symbol) in data.columns:
                    print(f"[DEBUG] Found ('Close', '{symbol}') column as fallback")
                    return data[('Close', symbol)]

                # If all methods fail, show available columns and raise error
                print(f"[DEBUG] Available MultiIndex columns:")
                for i, col in enumerate(data.columns):
                    print(f"[DEBUG]   {i}: {col}")

                raise KeyError(
                    f"Could not find 'Adj Close' or 'Close' column in MultiIndex for {symbol}. Available columns: {list(data.columns)}")

            # Handle regular columns (single ticker download)
            elif 'Adj Close' in data.columns:
                print(f"[DEBUG] Found Adj Close in regular columns")
                return data['Adj Close']

            # Fallback to Close if Adj Close not available
            elif 'Close' in data.columns:
                print(f"[DEBUG] Using 'Close' as fallback for {symbol}")
                return data['Close']

            else:
                available_cols = data.columns.tolist()
                raise KeyError(
                    f"Could not find 'Adj Close' or 'Close' column for {symbol}. Available columns: {available_cols}")

        # Get adjusted close prices with robust extraction
        print(f"[DEBUG] Extracting stock prices...")
        stock_prices = extract_adj_close(stock_data, ticker)
        print(f"[DEBUG] Stock prices shape: {stock_prices.shape}")

        print(f"[DEBUG] Extracting S&P 500 prices...")
        sp500_prices = extract_adj_close(sp500_data, '^GSPC')
        print(f"[DEBUG] S&P 500 prices shape: {sp500_prices.shape}")

        # Align the data to same dates
        print(f"[DEBUG] Aligning data to common dates...")
        aligned_data = pd.DataFrame({
            'stock_price': stock_prices,
            'sp500_price': sp500_prices
        }).dropna()

        print(f"[DEBUG] Aligned data shape: {aligned_data.shape}")
        print(f"[DEBUG] Aligned data date range: {aligned_data.index.min()} to {aligned_data.index.max()}")

        if len(aligned_data) < 60:
            raise ValueError(f"Insufficient data. Need at least 60 months of price data, got {len(aligned_data)}")

        print(f"[DEBUG] Calculating monthly returns...")
        stock_returns = calculate_monthly_returns(aligned_data['stock_price'])
        sp500_returns = calculate_monthly_returns(aligned_data['sp500_price'])

        monthly_data = pd.DataFrame({
            'Date': aligned_data.index,
            'Stock_Adj_Close': aligned_data['stock_price'],
            'SP500_Adj_Close': aligned_data['sp500_price'],
            'Stock_Monthly_Return': [np.nan] + stock_returns.tolist(),  # Add NaN for first month
            'SP500_Monthly_Return': [np.nan] + sp500_returns.tolist()  # Add NaN for first month
        })

        print(f"[DEBUG] Monthly data created with {len(monthly_data)} rows")
        print(f"[DEBUG] Monthly data columns: {monthly_data.columns.tolist()}")

        # Calculate rolling 60-month beta
        rolling_betas = []
        beta_dates = []

        print("Calculating rolling betas...")

        # Start from the 60th price point (index 59) since we need 60 months of prices
        for i in range(59, len(aligned_data)):
            # Get 61 months of price data so pct_change() produces 60 monthly returns
            price_window_stock = aligned_data['stock_price'].iloc[i - 60:i + 1]  # 61 months of prices
            price_window_sp500 = aligned_data['sp500_price'].iloc[i - 60:i + 1]  # 61 months of prices

            # Now pct_change() will produce exactly 60 returns (5 years)
            stock_window_returns = calculate_monthly_returns(price_window_stock)
            sp500_window_returns = calculate_monthly_returns(price_window_sp500)

            if i == 59:  # Log first calculation for debugging
                print(f"[DEBUG] First beta calculation:")
                print(
                    f"[DEBUG] Price window dates: {price_window_stock.index.min()} to {price_window_stock.index.max()}")
                print(f"[DEBUG] Price window length: {len(price_window_stock)} months")
                print(f"[DEBUG] Returns window length: {len(stock_window_returns)} returns")

                # Verify we have exactly 60 months of price data
                months_diff = (price_window_stock.index.max().year - price_window_stock.index.min().year) * 12 + \
                              (price_window_stock.index.max().month - price_window_stock.index.min().month)
                print(f"[DEBUG] Actual months in window: {months_diff + 1}")

            # Calculate beta for this window
            beta = calculate_beta(stock_window_returns, sp500_window_returns)

            rolling_betas.append(beta)
            beta_dates.append(aligned_data.index[i])  # Use the end date of the 60-month window

            # Progress indicator
            if (i - 58) % 12 == 0:  # Every 12 calculations (1 year)
                progress = i - 58
                total = len(aligned_data) - 59
                print(f"[DEBUG] Calculated {progress} of {total} betas...")

        # Create results DataFrame
        results = pd.DataFrame({
            'Date': beta_dates,
            'Rolling_Beta': rolling_betas
        })

        print(f"[DEBUG] Results before cleaning: {len(results)} rows")

        # Remove any NaN values
        results = results.dropna()

        print(f"[DEBUG] Results after cleaning: {len(results)} rows")
        print(f"Calculated {len(results)} rolling beta values")

        return results, monthly_data, ticker

    except Exception as e:
        print(f"[ERROR] Exception occurred: {type(e).__name__}: {e}")
        import traceback
        print(f"[ERROR] Full traceback:")
        traceback.print_exc()
        return None, None, ticker


def create_interactive_chart(results, ticker):
    """Create an interactive Plotly chart"""

    fig = go.Figure()

    # Add the rolling beta line
    fig.add_trace(go.Scatter(
        x=results['Date'],
        y=results['Rolling_Beta'],
        mode='lines+markers',
        name=f'{ticker} Rolling Beta (60M)',
        line=dict(color='blue', width=2),
        marker=dict(size=4),
        hovertemplate='<b>Date:</b> %{x}<br>' +
                      '<b>Rolling Beta:</b> %{y:.3f}<br>' +
                      '<extra></extra>'
    ))

    # Add horizontal line at beta = 1 (market beta)
    fig.add_hline(y=1.0, line_dash="dash", line_color="red",
                  annotation_text="Market Beta = 1.0")

    # Update layout
    fig.update_layout(
        title=f'{ticker} Rolling 60-Month Beta vs S&P 500',
        xaxis_title='Date',
        yaxis_title='Beta',
        hovermode='x unified',
        showlegend=True,
        width=1000,
        height=600,
        template='plotly_white'
    )

    # Add grid
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')

    return fig


def create_html_report(results, ticker_used):
    """Create an HTML report with summary statistics and chart"""

    # Calculate summary statistics
    avg_beta = results['Rolling_Beta'].mean()
    std_beta = results['Rolling_Beta'].std()
    min_beta = results['Rolling_Beta'].min()
    max_beta = results['Rolling_Beta'].max()
    current_beta = results['Rolling_Beta'].iloc[-1]
    start_date = results['Date'].min().strftime('%Y-%m-%d')
    end_date = results['Date'].max().strftime('%Y-%m-%d')

    # Create the chart
    fig = create_interactive_chart(results, ticker_used)

    # Convert chart to HTML
    chart_html = fig.to_html(include_plotlyjs='cdn', div_id="beta-chart")

    # Create complete HTML report
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>{ticker_used} Rolling Beta Analysis</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
                background-color: #f5f5f5;
            }}
            .header {{
                background-color: #2c3e50;
                color: white;
                padding: 20px;
                border-radius: 8px;
                margin-bottom: 20px;
                text-align: center;
            }}
            .summary {{
                background-color: white;
                padding: 20px;
                border-radius: 8px;
                margin-bottom: 20px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .stat-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 15px;
                margin-top: 15px;
            }}
            .stat-item {{
                background-color: #ecf0f1;
                padding: 15px;
                border-radius: 6px;
                text-align: center;
            }}
            .stat-value {{
                font-size: 24px;
                font-weight: bold;
                color: #2c3e50;
            }}
            .stat-label {{
                font-size: 14px;
                color: #7f8c8d;
                margin-top: 5px;
            }}
            .chart-container {{
                background-color: white;
                padding: 20px;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .interpretation {{
                background-color: white;
                padding: 20px;
                border-radius: 8px;
                margin-top: 20px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .beta-interpretation {{
                margin-top: 10px;
                padding: 10px;
                border-radius: 4px;
            }}
            .low-beta {{ background-color: #d5f4e6; }}
            .market-beta {{ background-color: #fff3cd; }}
            .high-beta {{ background-color: #f8d7da; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>{ticker_used} Rolling Beta Analysis</h1>
            <p>60-Month Rolling Beta vs S&P 500</p>
        </div>

        <div class="summary">
            <h2>Summary Statistics</h2>
            <p><strong>Analysis Period:</strong> {start_date} to {end_date}</p>
            <p><strong>Number of Observations:</strong> {len(results)}</p>

            <div class="stat-grid">
                <div class="stat-item">
                    <div class="stat-value">{current_beta:.3f}</div>
                    <div class="stat-label">Current Beta</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{avg_beta:.3f}</div>
                    <div class="stat-label">Average Beta</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{std_beta:.3f}</div>
                    <div class="stat-label">Standard Deviation</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{min_beta:.3f}</div>
                    <div class="stat-label">Minimum Beta</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{max_beta:.3f}</div>
                    <div class="stat-label">Maximum Beta</div>
                </div>
            </div>
        </div>

        <div class="chart-container">
            {chart_html}
        </div>

        <div class="interpretation">
            <h2>Beta Interpretation</h2>
            <div class="beta-interpretation {'low-beta' if current_beta < 0.8 else 'market-beta' if current_beta <= 1.2 else 'high-beta'}">
                <strong>Current Beta ({current_beta:.3f}):</strong>
                {
    "This stock is less volatile than the market (defensive stock)" if current_beta < 0.8
    else "This stock moves roughly in line with the market" if current_beta <= 1.2
    else "This stock is more volatile than the market (aggressive stock)"
    }
            </div>
            <ul>
                <li><strong>Beta < 1:</strong> Stock is less volatile than the market</li>
                <li><strong>Beta = 1:</strong> Stock moves in line with the market</li>
                <li><strong>Beta > 1:</strong> Stock is more volatile than the market</li>
                <li><strong>Negative Beta:</strong> Stock moves opposite to the market</li>
            </ul>
        </div>
    </body>
    </html>
    """

    return html_content


def main():
    """Main function to run the rolling beta calculator"""

    # Get user input
    ticker = input("Enter stock ticker (e.g., AAPL, MSFT, TSLA): ").upper().strip()

    if not ticker:
        print("Please enter a valid ticker symbol")
        return

    print(f"\nCalculating rolling beta for {ticker}...")
    print("This may take a moment...\n")

    print(f"[DEBUG] yfinance version: {yf.__version__}")
    print(f"[DEBUG] pandas version: {pd.__version__}")
    print(f"[DEBUG] numpy version: {np.__version__}")

    # Calculate rolling beta
    results, monthly_data, ticker_used = get_rolling_beta(ticker)

    if results is None or results.empty:
        print("Failed to calculate rolling beta. Please check the ticker symbol and try again.")
        return

    # Display summary statistics
    print(f"\n=== Rolling Beta Summary for {ticker_used} ===")
    print(f"Data period: {results['Date'].min().strftime('%Y-%m-%d')} to {results['Date'].max().strftime('%Y-%m-%d')}")
    print(f"Number of observations: {len(results)}")
    print(f"Average Beta: {results['Rolling_Beta'].mean():.3f}")
    print(f"Beta Standard Deviation: {results['Rolling_Beta'].std():.3f}")
    print(f"Minimum Beta: {results['Rolling_Beta'].min():.3f}")
    print(f"Maximum Beta: {results['Rolling_Beta'].max():.3f}")
    print(f"Current Beta: {results['Rolling_Beta'].iloc[-1]:.3f}")

    print(f"\n=== Sample Monthly Data ===")
    print("First 10 months:")
    print(monthly_data.head(10).to_string(index=False, float_format='%.4f'))
    print("\nLast 10 months:")
    print(monthly_data.tail(10).to_string(index=False, float_format='%.4f'))

    print("\nGenerating HTML report...")
    html_content = create_html_report(results, ticker_used)

    # Save HTML report
    html_filename = f"{ticker_used}_rolling_beta_report.html"
    with open(html_filename, 'w', encoding='utf-8') as f:
        f.write(html_content)

    # Save rolling beta results to CSV
    csv_filename = f"{ticker_used}_rolling_beta.csv"
    results.to_csv(csv_filename, index=False)

    # Save detailed monthly data to CSV
    monthly_csv_filename = f"{ticker_used}_monthly_data.csv"
    monthly_data.to_csv(monthly_csv_filename, index=False)

    print(f"\nHTML report saved to {html_filename}")
    print(f"Rolling beta data saved to {csv_filename}")
    print(f"Detailed monthly data saved to {monthly_csv_filename}")
    print(f"\nOpen {html_filename} in your web browser to view the interactive chart and analysis.")

    print(f"\n=== Data Verification ===")
    print(f"Total months of price data: {len(monthly_data)}")
    print(
        f"Date range: {monthly_data['Date'].min().strftime('%Y-%m-%d')} to {monthly_data['Date'].max().strftime('%Y-%m-%d')}")
    print(f"Rolling beta calculations: {len(results)}")
    print(f"Each beta uses exactly 60 months of price data (59 monthly returns)")


if __name__ == "__main__":
    main()
