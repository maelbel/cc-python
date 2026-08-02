import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration de l'affichage pandas
UNIT_PRICE = 'Unit Price'
UNIT_PRICE_DISCOUNT_PCT = 'Unit Price Discount Pct'
ORDER_QUANTITY = 'Order Quantity'
EXTENDED_AMOUNT = 'Extended Amount'
PRODUCT_STANDARD_COST = 'Product Standard Cost'
TOTAL_PRODUCT_COST = 'Total Product Cost'
SALES_AMOUNT = 'Sales Amount'
EXPECTED_EXTENDED_AMOUNT = 'Expected Extended Amount'
IS_CORRECT = 'Is Correct'
SALES_ORDER_LINE = 'Sales Order Line'
LINE_NUMBER = 'Line number'
FULL_DATE = 'Full Date'
STANDARD_COST = 'Standard Cost'
CATEGORY = 'Category'
MODEL = 'Model'
DATE_COLUMN = 'Date'
COUNTRY = 'Country'
REGION = 'Region'
RESELLER = 'Reseller'
RESELLER_ID = 'Reseller ID'
BUSINESS_TYPE = 'Business Type'

SHEET_NAMES = {
    'orders': 'Sales Order_data',
    'territories': 'Sales Territory_data',
    'sales': 'Sales_data',
    'resellers': 'Reseller_data',
    'dates': 'Date_data',
    'products': 'Product_data',
    'customers': 'Customer_data',
}

KEY_COLUMNS = [
    'SalesOrderLineKey',
    'ResellerKey',
    'CustomerKey',
    'ProductKey',
    'OrderDateKey',
    'DueDateKey',
    'ShipDateKey',
    'SalesTerritoryKey',
]


def configure_display_options() -> None:
    pd.set_option('display.max_columns', 12)
    pd.set_option('display.max_rows', 100)
    pd.set_option('display.max_colwidth', 20)
    pd.set_option('display.width', 240)

    try:
        pd.set_option('display.min_columns', 6)
    except pd.errors.OptionError:
        pass


def configure_matplotlib_style() -> None:
    plt.style.use('seaborn-v0_8-darkgrid')
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.titlesize': 14,
        'axes.labelsize': 11,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'figure.facecolor': 'white',
        'axes.facecolor': '#f7f7f7',
    })


def get_paths() -> tuple[Path, Path, Path]:
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / 'data.xlsx'
    output_dir = base_dir / 'output'
    output_dir.mkdir(exist_ok=True)
    return base_dir, data_path, output_dir


def load_frames(data_path: Path) -> dict[str, pd.DataFrame]:
    return {name: pd.read_excel(data_path, sheet_name=sheet_name) for name, sheet_name in SHEET_NAMES.items()}


def clean_missing_values(frame: pd.DataFrame, frame_name: str) -> None:
    print(f'===== {frame_name.upper()} =====')
    missing_columns = frame.columns[frame.isna().any()].tolist()
    print('Colonnes avec valeurs vides :', missing_columns if missing_columns else 'aucune')

    for column in missing_columns:
        if pd.api.types.is_datetime64_any_dtype(frame[column]):
            frame[column] = frame[column].fillna(pd.Timestamp('NaT'))
        elif pd.api.types.is_numeric_dtype(frame[column]):
            if column.lower().endswith('key') or 'key' in column.lower():
                frame[column] = frame[column].fillna(-1)
            else:
                frame[column] = frame[column].fillna(0)
        else:
            frame[column] = frame[column].fillna('Unknown')

    print('Valeurs vides restantes :', int(frame.isna().sum().sum()))
    print('Types de colonnes après nettoyage :')
    print(frame.dtypes)
    print()


def prepare_sales_data(sales: pd.DataFrame) -> pd.DataFrame:
    sales[UNIT_PRICE] = pd.to_numeric(sales[UNIT_PRICE], errors='coerce')
    sales[UNIT_PRICE_DISCOUNT_PCT] = pd.to_numeric(sales[UNIT_PRICE_DISCOUNT_PCT], errors='coerce').fillna(0)
    sales[ORDER_QUANTITY] = pd.to_numeric(sales[ORDER_QUANTITY], errors='coerce').fillna(0)
    sales[EXTENDED_AMOUNT] = pd.to_numeric(sales[EXTENDED_AMOUNT], errors='coerce')
    sales[PRODUCT_STANDARD_COST] = pd.to_numeric(sales[PRODUCT_STANDARD_COST], errors='coerce')
    sales[TOTAL_PRODUCT_COST] = pd.to_numeric(sales[TOTAL_PRODUCT_COST], errors='coerce')
    sales[SALES_AMOUNT] = pd.to_numeric(sales[SALES_AMOUNT], errors='coerce')

    sales[EXPECTED_EXTENDED_AMOUNT] = (
        sales[ORDER_QUANTITY] * sales[UNIT_PRICE] * (1 - sales[UNIT_PRICE_DISCOUNT_PCT] / 100)
    )
    sales[IS_CORRECT] = np.isclose(sales[EXTENDED_AMOUNT], sales[EXPECTED_EXTENDED_AMOUNT], atol=1e-6, rtol=1e-6)

    rows_with_discount = sales.loc[sales[UNIT_PRICE_DISCOUNT_PCT] > 0]
    print('===== VÉRIFICATION DES VENTES AVEC REMISE =====')
    print('Nombre de lignes avec remise non nulle :', len(rows_with_discount))
    print('Nombre de lignes incohérentes :', int((~rows_with_discount[IS_CORRECT]).sum()))

    inconsistent_rows = ~rows_with_discount[IS_CORRECT]
    if inconsistent_rows.any():
        mismatch = rows_with_discount.loc[inconsistent_rows, [EXTENDED_AMOUNT, EXPECTED_EXTENDED_AMOUNT]]
        print(mismatch.head())
        sales.loc[mismatch.index, EXTENDED_AMOUNT] = sales.loc[mismatch.index, EXPECTED_EXTENDED_AMOUNT]
        print('Corrections appliquées sur Extended Amount.')
    else:
        print('Les montants de vente sont déjà cohérents pour les lignes avec remise.')

    sales['Price ratio'] = sales[UNIT_PRICE] / sales[PRODUCT_STANDARD_COST].replace(0, np.nan)
    sales['Margin'] = sales[SALES_AMOUNT] - sales[TOTAL_PRODUCT_COST]
    return sales


def prepare_orders_and_products(orders: pd.DataFrame, sales: pd.DataFrame, products: pd.DataFrame, dates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    orders[LINE_NUMBER] = orders[SALES_ORDER_LINE].astype(str).str.extract(r'(\d+)\s*$', expand=False)
    orders[LINE_NUMBER] = pd.to_numeric(orders[LINE_NUMBER], errors='coerce').astype('Int64')

    if DATE_COLUMN in dates.columns:
        dates[DATE_COLUMN] = pd.to_datetime(dates[DATE_COLUMN], errors='coerce')
    if FULL_DATE in dates.columns:
        dates[FULL_DATE] = pd.to_datetime(dates[FULL_DATE], errors='coerce')

    for column in KEY_COLUMNS:
        if column in sales.columns:
            sales[column] = pd.to_numeric(sales[column], errors='coerce').astype('Int64')

    print('\n===== COLONNES AJOUTÉES =====')
    print(sales[['Price ratio', 'Margin']].head())
    print(orders[[SALES_ORDER_LINE, LINE_NUMBER]].head())

    if STANDARD_COST in products.columns and CATEGORY in products.columns:
        products[STANDARD_COST] = pd.to_numeric(products[STANDARD_COST], errors='coerce').fillna(0)
        standard_cost = products[STANDARD_COST]
        print('\n===== DISTRIBUTION DU COÛT STANDARD =====')
        print('Médiane :', standard_cost.median())
        print('Écart-type :', standard_cost.std())
        print('Variance :', standard_cost.var())
        print('\n===== PAR CATÉGORIE =====')
        grouped = products.groupby(CATEGORY)[STANDARD_COST].agg(['median', 'std', 'var'])
        print(grouped)
    else:
        print('Colonnes Standard Cost ou Category introuvables dans products.')

    return orders, sales, products, dates


def build_sales_context(sales: pd.DataFrame, territories: pd.DataFrame, products: pd.DataFrame, dates: pd.DataFrame, resellers: pd.DataFrame) -> pd.DataFrame:
    sales_with_context = sales.copy()
    sales_with_context['OrderDateKey'] = pd.to_numeric(sales_with_context['OrderDateKey'], errors='coerce')

    if 'DateKey' in dates.columns and DATE_COLUMN in dates.columns:
        dates_clean = dates[['DateKey', DATE_COLUMN]].copy()
        dates_clean['DateKey'] = pd.to_numeric(dates_clean['DateKey'], errors='coerce')
        sales_with_context = sales_with_context.merge(dates_clean, left_on='OrderDateKey', right_on='DateKey', how='left')
        sales_with_context[DATE_COLUMN] = pd.to_datetime(sales_with_context[DATE_COLUMN], errors='coerce')

    if 'SalesTerritoryKey' in territories.columns and COUNTRY in territories.columns and REGION in territories.columns:
        territories_clean = territories[['SalesTerritoryKey', COUNTRY, REGION]].copy()
        sales_with_context = sales_with_context.merge(
            territories_clean,
            left_on='SalesTerritoryKey',
            right_on='SalesTerritoryKey',
            how='left',
        )

    if 'ProductKey' in products.columns and MODEL in products.columns:
        products_clean = products[['ProductKey', MODEL]].copy()
        sales_with_context = sales_with_context.merge(products_clean, left_on='ProductKey', right_on='ProductKey', how='left')

    if 'ResellerKey' in sales_with_context.columns and 'ResellerKey' in resellers.columns:
        resellers_clean = resellers[['ResellerKey', RESELLER_ID, RESELLER, BUSINESS_TYPE]].copy()
        sales_with_context = sales_with_context.merge(
            resellers_clean,
            left_on='ResellerKey',
            right_on='ResellerKey',
            how='left',
        )
        sales_with_context[RESELLER] = sales_with_context[RESELLER].fillna('Unknown')
        sales_with_context[RESELLER_ID] = sales_with_context[RESELLER_ID].fillna('Unknown')
        sales_with_context[BUSINESS_TYPE] = sales_with_context[BUSINESS_TYPE].fillna('Unknown')

    return sales_with_context


def save_plot(output_dir: Path, filename: str, plot_builder) -> None:
    plt.figure(figsize=(12, 8))
    plot_builder()
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300)
    plt.close()


def create_eda_plots(sales_with_context: pd.DataFrame, output_dir: Path) -> None:
    territory_sales = sales_with_context.groupby([COUNTRY, REGION], dropna=False)[SALES_AMOUNT].sum().reset_index()
    territory_sales = territory_sales.sort_values(SALES_AMOUNT, ascending=False)

    def territory_plot() -> None:
        ax = plt.gca()
        bars = ax.barh(
            territory_sales[COUNTRY] + '\n' + territory_sales[REGION],
            territory_sales[SALES_AMOUNT],
            color=plt.cm.viridis(np.linspace(0.25, 0.95, len(territory_sales))),
        )
        ax.set_xlabel('Total des ventes')
        ax.set_title('Total des ventes par territoire')
        ax.invert_yaxis()
        for bar, value in zip(bars, territory_sales[SALES_AMOUNT]):
            ax.text(value, bar.get_y() + bar.get_height() / 2, f'{value:,.0f}', va='center', ha='left', fontsize=8)

    save_plot(output_dir, 'territory_sales.png', territory_plot)

    model_sales = sales_with_context.groupby(MODEL, dropna=False)[SALES_AMOUNT].sum().reset_index()
    model_sales = model_sales.sort_values(SALES_AMOUNT, ascending=False)

    def model_plot() -> None:
        labels = [str(label) for label in model_sales[MODEL].head(10).astype(str).tolist()]
        values = model_sales[SALES_AMOUNT].head(10).to_numpy()

        def autopct_fn(pct: float) -> str:
            total = values.sum()
            value = pct * total / 100
            return f'{pct:.1f}%\n{value:,.0f}$'

        plt.pie(
            values,
            labels=labels,
            autopct=autopct_fn,
            startangle=90,
            colors=[plt.cm.Set3(x) for x in np.linspace(0.1, 0.9, len(values))],
            wedgeprops={'linewidth': 1, 'edgecolor': 'white'},
        )
        plt.title('Top 10 des ventes par modèle de produit')

    save_plot(output_dir, 'model_sales_pie.png', model_plot)

    sales_daily = sales_with_context.sort_values(DATE_COLUMN)
    sales_daily = sales_daily.groupby(DATE_COLUMN, as_index=False)[SALES_AMOUNT].sum()
    sales_daily['rolling_7d'] = sales_daily[SALES_AMOUNT].rolling(window=7, min_periods=1).mean()
    sales_daily['rolling_30d'] = sales_daily[SALES_AMOUNT].rolling(window=30, min_periods=1).mean()

    def trend_plot() -> None:
        plt.plot(sales_daily[DATE_COLUMN], sales_daily[SALES_AMOUNT], label='Ventes quotidiennes', alpha=0.6)
        plt.plot(sales_daily[DATE_COLUMN], sales_daily['rolling_7d'], label='Moyenne mobile 7 jours', linewidth=2)
        plt.plot(sales_daily[DATE_COLUMN], sales_daily['rolling_30d'], label='Moyenne mobile 30 jours', linewidth=2)
        plt.xlabel('Date')
        plt.ylabel('Ventes')
        plt.title('Tendances des ventes par jour avec lissage')
        plt.legend()

    save_plot(output_dir, 'sales_trends.png', trend_plot)


def create_scatter_plot(scatter_data: pd.DataFrame, scatter_sizes: np.ndarray, output_dir: Path) -> None:
    def scatter_plot() -> None:
        ax = plt.gca()
        scatter = ax.scatter(
            scatter_data[SALES_AMOUNT],
            scatter_data['Margin'],
            s=scatter_sizes,
            c=scatter_data[UNIT_PRICE],
            cmap='viridis',
            alpha=0.7,
            edgecolors='k',
            linewidths=0.3,
        )
        ax.set_xlabel('Total des ventes')
        ax.set_ylabel('Marge')
        ax.set_title('Nuage de points : ventes vs marge')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Prix unitaire')

    save_plot(output_dir, 'sales_scatter.png', scatter_plot)


def build_boxplot_groups(boxplot_data: pd.DataFrame) -> tuple[list[np.ndarray], list[str]]:
    territories = sorted(boxplot_data[COUNTRY].dropna().astype(str).unique())
    boxplot_groups: list[np.ndarray] = []
    labels: list[str] = []
    for territory in territories:
        territory_values = boxplot_data.loc[boxplot_data[COUNTRY] == territory, SALES_AMOUNT]
        if not territory_values.empty:
            boxplot_groups.append(territory_values.to_numpy())
            labels.append(territory)
    return boxplot_groups, labels


def create_boxplot_plot(boxplot_groups: list[np.ndarray], labels: list[str], output_dir: Path) -> None:
    def boxplot() -> None:
        ax = plt.gca()
        box = ax.boxplot(boxplot_groups, patch_artist=True)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        for patch, color in zip(box['boxes'], plt.cm.Set3(np.linspace(0.1, 0.9, len(labels)))):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title('Distribution des ventes par territoire (valeurs par modèle)')
        ax.set_ylabel('Ventes')
        ax.set_xlabel('Territoire')

    save_plot(output_dir, 'sales_boxplot.png', boxplot)


def create_heatmap_plot(corr_frame: pd.DataFrame, output_dir: Path) -> None:
    def heatmap_plot() -> None:
        ax = plt.gca()
        image = ax.imshow(corr_frame, cmap='coolwarm', vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr_frame.columns)))
        ax.set_xticklabels(corr_frame.columns, rotation=45, ha='right')
        ax.set_yticks(range(len(corr_frame.index)))
        ax.set_yticklabels(corr_frame.index)
        ax.set_title('Carte de chaleur des corrélations')
        for i in range(corr_frame.shape[0]):
            for j in range(corr_frame.shape[1]):
                raw_value = corr_frame.iloc[i, j]
                value = float(raw_value) if isinstance(raw_value, (np.number, int, float)) else 0.0
                ax.text(j, i, f'{value:.2f}', ha='center', va='center', color='white' if abs(value) > 0.5 else 'black')
        plt.colorbar(image, ax=ax, label='Corrélation')

    save_plot(output_dir, 'correlation_heatmap.png', heatmap_plot)


def create_pie_chart(values: np.ndarray, labels: list[str], title: str, cmap_name: str, output_dir: Path, filename: str) -> None:
    def pie_plot() -> None:
        def autopct_fn(pct: float) -> str:
            total = values.sum()
            value = pct * total / 100
            return f'{pct:.1f}%\n{value:,.0f}$'

        plt.pie(
            values,
            labels=labels,
            autopct=autopct_fn,
            startangle=90,
            colors=[getattr(plt.cm, cmap_name)(x) for x in np.linspace(0.1, 0.9, len(values))],
            wedgeprops={'linewidth': 1, 'edgecolor': 'white'},
        )
        plt.title(title)

    save_plot(output_dir, filename, pie_plot)


def create_advanced_visualizations(sales_with_context: pd.DataFrame, output_dir: Path) -> None:
    scatter_data = sales_with_context.dropna(subset=[SALES_AMOUNT, 'Margin', UNIT_PRICE]).copy()
    scatter_data = scatter_data.sample(n=min(6000, len(scatter_data)), random_state=42)
    scatter_sizes = np.clip(scatter_data[UNIT_PRICE] / max(scatter_data[UNIT_PRICE].max(), 1) * 250 + 30, 20, 400)
    create_scatter_plot(scatter_data, scatter_sizes, output_dir)

    boxplot_data = (
        sales_with_context.groupby(['Country', 'Region', MODEL], dropna=False)[SALES_AMOUNT]
        .sum()
        .reset_index(name=SALES_AMOUNT)
    )
    boxplot_groups, labels = build_boxplot_groups(boxplot_data)
    create_boxplot_plot(boxplot_groups, labels, output_dir)

    corr_columns = [SALES_AMOUNT, 'Margin', TOTAL_PRODUCT_COST, UNIT_PRICE, ORDER_QUANTITY]
    corr_frame = sales_with_context[corr_columns].corr()
    create_heatmap_plot(corr_frame, output_dir)

    territory_share = sales_with_context.groupby(COUNTRY, dropna=False)[SALES_AMOUNT].sum().sort_values(ascending=False).head(8)
    product_share = sales_with_context.groupby(MODEL, dropna=False)[SALES_AMOUNT].sum().sort_values(ascending=False).head(8)
    create_pie_chart(
        territory_share.to_numpy(),
        [str(label) for label in territory_share.index],
        'Part des ventes par territoire',
        'Set2',
        output_dir,
        'territory_market_share.png',
    )
    create_pie_chart(
        product_share.to_numpy(),
        [str(label) for label in product_share.index],
        'Part des ventes par produit',
        'Paired',
        output_dir,
        'product_market_share.png',
    )


def create_time_series_plot(series: pd.Series, output_dir: Path, filename: str, title: str, ylabel: str) -> None:
    def plot_series() -> None:
        ax = plt.gca()
        dates = np.array(series.index, dtype=object)
        values = np.array(series.values, dtype=float)
        ax.plot(dates, values, marker='o', linewidth=2, color='#1f77b4')
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Date')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45, ha='right')

    save_plot(output_dir, filename, plot_series)


def create_candlestick_style_plot(series: pd.Series, output_dir: Path, filename: str, title: str) -> None:
    def plot_candles() -> None:
        ax = plt.gca()
        values = series.to_numpy(dtype=float)
        opens = np.r_[values[0], values[:-1]]
        closes = values
        highs = np.maximum(opens, closes)
        lows = np.minimum(opens, closes)
        x_positions = np.arange(len(series))

        for idx, (open_value, close_value, low_value, high_value) in enumerate(zip(opens, closes, lows, highs)):
            color = '#2ca02c' if close_value >= open_value else '#d62728'
            ax.vlines(x_positions[idx], low_value, high_value, color='black', linewidth=1.2)
            ax.bar(
                x_positions[idx],
                abs(close_value - open_value),
                bottom=min(open_value, close_value),
                color=color,
                width=0.45,
                alpha=0.75,
            )

        ax.set_title(title)
        ax.set_ylabel('Ventes')
        ax.set_xlabel('Période')
        ax.set_xticks(x_positions)
        ax.set_xticklabels([str(date) for date in series.index], rotation=45, ha='right')
        ax.grid(True, alpha=0.3)

    save_plot(output_dir, filename, plot_candles)


def analyze_temporal_sales(sales_with_context: pd.DataFrame, output_dir: Path) -> None:
    temporal_sales = sales_with_context.dropna(subset=[DATE_COLUMN]).copy()
    temporal_sales[DATE_COLUMN] = pd.to_datetime(temporal_sales[DATE_COLUMN], errors='coerce')
    temporal_sales = temporal_sales.dropna(subset=[DATE_COLUMN]).sort_values(DATE_COLUMN)

    time_series = temporal_sales.set_index(DATE_COLUMN)[SALES_AMOUNT].sort_index()
    monthly_sales = time_series.resample('ME').sum().fillna(0)
    quarterly_sales = monthly_sales.resample('QE').sum().fillna(0)
    yearly_sales = monthly_sales.resample('YE').sum().fillna(0)

    print('\n===== ANALYSE TEMPORRELLE DES VENTES =====')
    print('\nVentes mensuelles :')
    print(monthly_sales.head())
    print('\nVentes trimestrielles :')
    print(quarterly_sales.head())
    print('\nVentes annuelles :')
    print(yearly_sales.head())

    monthly_sales.to_csv(output_dir / 'monthly_sales.csv')
    quarterly_sales.to_csv(output_dir / 'quarterly_sales.csv')
    yearly_sales.to_csv(output_dir / 'yearly_sales.csv')

    create_time_series_plot(monthly_sales, output_dir, 'monthly_sales.png', 'Évolution mensuelle des ventes', 'Ventes mensuelles')
    create_time_series_plot(quarterly_sales, output_dir, 'quarterly_sales.png', 'Évolution trimestrielle des ventes', 'Ventes trimestrielles')
    create_time_series_plot(yearly_sales, output_dir, 'yearly_sales.png', 'Évolution annuelle des ventes', 'Ventes annuelles')
    create_candlestick_style_plot(monthly_sales, output_dir, 'monthly_sales_candlestick.png', 'Tendance mensuelle en style bougies')


def create_reseller_bar_chart(performance: pd.DataFrame, output_dir: Path) -> None:
    def reseller_bar_plot() -> None:
        ax = plt.gca()
        top = performance.head(10).copy()
        bars = ax.bar(top[RESELLER].astype(str), top['ventes_totales'], color=plt.cm.viridis(np.linspace(0.2, 0.9, len(top))))
        ax.set_title('Top 10 des revendeurs par ventes totales')
        ax.set_ylabel('Ventes totales')
        ax.set_xlabel('Revendeur')
        ax.tick_params(axis='x', rotation=45)
        for bar, value in zip(bars, top['ventes_totales']):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f'{value:,.0f}', ha='center', va='bottom', fontsize=8)

    save_plot(output_dir, 'reseller_sales_bar.png', reseller_bar_plot)


def create_reseller_pie_chart(performance: pd.DataFrame, output_dir: Path) -> None:
    top = performance.head(8).copy()
    create_pie_chart(
        top['ventes_totales'].to_numpy(dtype=float),
        [str(label) for label in top[RESELLER].astype(str)],
        'Répartition des ventes par revendeur',
        'Set3',
        output_dir,
        'reseller_sales_pie.png',
    )


def create_reseller_period_comparison(sales_with_context: pd.DataFrame, performance: pd.DataFrame, output_dir: Path) -> None:
    def reseller_period_plot() -> None:
        ax = plt.gca()
        top_resellers = performance.head(5)[RESELLER].astype(str).tolist()
        reseller_period_data = sales_with_context[sales_with_context[RESELLER].isin(top_resellers)].copy()
        reseller_period_data[DATE_COLUMN] = pd.to_datetime(reseller_period_data[DATE_COLUMN], errors='coerce')
        reseller_period_data = reseller_period_data.dropna(subset=[DATE_COLUMN]).copy()
        reseller_period_data['Period'] = reseller_period_data[DATE_COLUMN].dt.to_period('M').astype(str)
        comparison = (
            reseller_period_data.groupby(['Period', RESELLER], dropna=False)[SALES_AMOUNT]
            .sum()
            .unstack(fill_value=0)
            .tail(6)
        )
        if comparison.empty:
            return
        x = np.arange(len(comparison.index))
        width = 0.15
        for idx, reseller in enumerate(top_resellers):
            values = comparison[reseller].to_numpy(dtype=float) if reseller in comparison.columns else np.zeros(len(comparison.index))
            ax.bar(x + (idx - (len(top_resellers) - 1) / 2) * width, values, width=width, label=reseller)
        ax.set_title('Comparaison mensuelle des revendeurs les plus performants')
        ax.set_ylabel('Ventes')
        ax.set_xlabel('Période')
        ax.set_xticks(x)
        ax.set_xticklabels(comparison.index, rotation=45, ha='right')
        ax.legend()

    save_plot(output_dir, 'reseller_period_comparison.png', reseller_period_plot)


def analyze_reseller_performance(sales_with_context: pd.DataFrame, output_dir: Path) -> None:
    reseller_data = sales_with_context.dropna(subset=[RESELLER]).copy()
    reseller_data[DATE_COLUMN] = pd.to_datetime(reseller_data[DATE_COLUMN], errors='coerce')
    reseller_data = reseller_data.dropna(subset=[DATE_COLUMN]).copy()

    performance = (
        reseller_data.groupby([RESELLER, RESELLER_ID, BUSINESS_TYPE], dropna=False).agg(
            ventes_totales=(SALES_AMOUNT, 'sum'),
            marge_totale=('Margin', 'sum'),
            nombre_commandes=('SalesOrderLineKey', 'nunique'),
            quantite_totale=(ORDER_QUANTITY, 'sum'),
            moyenne_vente=(SALES_AMOUNT, 'mean'),
        ).reset_index()
    )
    performance = performance.sort_values('ventes_totales', ascending=False).reset_index(drop=True)
    performance['part_de_marche'] = (performance['ventes_totales'] / performance['ventes_totales'].sum() * 100).round(2)

    print('\n===== PERFORMANCES DES REVENDEURS =====')
    print(performance.head(10))

    top_resellers = performance.head(10).copy()
    top_resellers.to_csv(output_dir / 'reseller_performance.csv', index=False)
    performance.to_csv(output_dir / 'reseller_performance_full.csv', index=False)

    create_reseller_bar_chart(top_resellers, output_dir)
    create_reseller_pie_chart(top_resellers, output_dir)
    create_reseller_period_comparison(reseller_data, top_resellers, output_dir)


def print_pivot_tables(sales_with_context: pd.DataFrame) -> None:
    pivot_product_territory = pd.pivot_table(
        sales_with_context,
        values=SALES_AMOUNT,
        index=MODEL,
        columns=COUNTRY,
        aggfunc='sum',
        fill_value=0,
    )
    print('\n===== PIVOT TABLE : VENTES PAR MODÈLE ET TERRITOIRE =====')
    print(pivot_product_territory.head())

    pivot_category_region = pd.pivot_table(
        sales_with_context,
        values=SALES_AMOUNT,
        index=REGION,
        columns=MODEL,
        aggfunc='sum',
        fill_value=0,
    )
    print('\n===== PIVOT TABLE : VENTES PAR RÉGION ET MODÈLE =====')
    print(pivot_category_region.head())


def analyze_sales_statistics(sales_with_context: pd.DataFrame, output_dir: Path) -> None:
    sales_with_context = sales_with_context.copy()
    sales_with_context['Territory'] = (
        sales_with_context[COUNTRY].fillna('Unknown').astype(str)
        + ' / '
        + sales_with_context[REGION].fillna('Unknown').astype(str)
    )

    statistics_by_territory = (
        sales_with_context.groupby('Territory')[SALES_AMOUNT]
        .agg(['count', 'mean', 'median', 'std', 'min', 'max'])
        .rename(columns={'count': 'Nombre de lignes', 'mean': 'Moyenne', 'median': 'Médiane', 'std': 'Écart-type', 'min': 'Minimum', 'max': 'Maximum'})
    )
    statistics_by_territory['Q1'] = sales_with_context.groupby('Territory')[SALES_AMOUNT].quantile(0.25)
    statistics_by_territory['Q3'] = sales_with_context.groupby('Territory')[SALES_AMOUNT].quantile(0.75)
    statistics_by_territory = statistics_by_territory.round(2)

    print('\n===== STATISTIQUES DES VENTES PAR TERRITOIRE =====')
    print(statistics_by_territory)

    territory_summary = (
        sales_with_context.groupby('Territory').agg(
            ventes_totales=(SALES_AMOUNT, 'sum'),
            profits_totaux=('Margin', 'sum'),
            cout_total=(TOTAL_PRODUCT_COST, 'sum'),
        ).round(2)
    )

    correlation_sales_profit = territory_summary['ventes_totales'].corr(territory_summary['profits_totaux'])
    correlation_cost_margin = territory_summary['cout_total'].corr(territory_summary['profits_totaux'])
    raw_correlation_sales_profit = sales_with_context[SALES_AMOUNT].corr(sales_with_context['Margin'])
    raw_correlation_cost_margin = sales_with_context[TOTAL_PRODUCT_COST].corr(sales_with_context['Margin'])

    print('\n===== CORRÉLATIONS =====')
    print('Corrélation ventes totales / profits (agrégat par territoire) :', round(correlation_sales_profit, 4))
    print('Corrélation coût total / marge (agrégat par territoire) :', round(correlation_cost_margin, 4))
    print('Corrélation ventes / marge (données brutes) :', round(raw_correlation_sales_profit, 4))
    print('Corrélation coût total / marge (données brutes) :', round(raw_correlation_cost_margin, 4))

    top_territories = territory_summary.sort_values('ventes_totales', ascending=False).head(5)
    print('\n===== TERRITOIRES LES PLUS PERFORMANTS =====')
    print(top_territories)

    top_products = (
        sales_with_context.groupby(MODEL, dropna=False)[SALES_AMOUNT]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )
    print('\n===== PRODUITS LES PLUS PERFORMANTS =====')
    print(top_products)

    territory_sales_totals = sales_with_context.groupby('Territory')[SALES_AMOUNT].sum()
    overall_mean = territory_sales_totals.mean()
    overall_std = territory_sales_totals.std(ddof=0)
    cv = (overall_std / overall_mean * 100) if overall_mean else np.nan

    print('\n===== TESTS STATISTIQUES DE RÉPARTITION DES VENTES =====')
    print('Moyenne des ventes par territoire :', round(overall_mean, 2))
    print('Écart-type des ventes par territoire :', round(overall_std, 2))
    print('Coefficient de variation :', round(cv, 2), '%')

    z_scores = ((territory_sales_totals - overall_mean) / overall_std).replace([np.inf, -np.inf], np.nan) if overall_std else pd.Series(np.nan, index=territory_sales_totals.index)
    print('Scores z par territoire :')
    print(z_scores.sort_values(ascending=False).round(2))

    statistics_by_territory.to_csv(output_dir / 'territory_stats.csv')
    territory_summary.to_csv(output_dir / 'territory_summary.csv')
    top_products.to_frame('sales_amount').to_csv(output_dir / 'top_products.csv')


def main() -> None:
    configure_display_options()
    _, data_path, output_dir = get_paths()
    frames = load_frames(data_path)

    for frame_name, frame in frames.items():
        clean_missing_values(frame, frame_name)

    sales = prepare_sales_data(frames['sales'])
    orders = frames['orders']
    products = frames['products']
    dates = frames['dates']
    territories = frames['territories']

    orders, sales, products, dates = prepare_orders_and_products(orders, sales, products, dates)
    configure_matplotlib_style()
    sales_with_context = build_sales_context(sales, territories, products, dates, frames['resellers'])
    create_eda_plots(sales_with_context, output_dir)
    create_advanced_visualizations(sales_with_context, output_dir)
    analyze_temporal_sales(sales_with_context, output_dir)
    analyze_reseller_performance(sales_with_context, output_dir)
    print_pivot_tables(sales_with_context)
    analyze_sales_statistics(sales_with_context, output_dir)


if __name__ == '__main__':
    main()
