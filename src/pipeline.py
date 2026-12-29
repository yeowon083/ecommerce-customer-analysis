import numpy as np
import pandas as pd


class DataAnalyzer:
    """상품 거래와 이미지 특성을 결합하고 고객별 구매 행동을 분석한다."""

    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None

    def load_data(self):
        self.df = pd.read_csv(
            self.data_path,
            dtype={"customer_id": str, "article_id": str},
            parse_dates=["order_date"],
        )
        return self.df

    def extract_features(self, image_path):
        with np.load(image_path) as archive:
            images = archive["images"]
            # 이미지 축을 유지하고 높이, 너비, RGB 축만 한 번에 집계한다.
            features = pd.DataFrame({
                "article_id": archive["article_ids"].astype(str),
                "image_mean": images.mean(axis=(1, 2, 3)),
                "image_std": images.std(axis=(1, 2, 3)),
            })
        orders = self.df.drop(columns=["image_mean", "image_std"], errors="ignore")
        self.df = orders.merge(features, on="article_id", how="left", validate="many_to_one")
        self.df["word_count"] = self.df["product_name"].str.split().str.len()
        self.df["amount"] = self.df["price"]
        return self.df

    def handle_missing(self, strategy="median", group_col="product_type_name"):
        """상품 설명과 이미지 통계를 그룹별로 대치한다."""
        return self.handle_missing_values(strategy=strategy, group_col=group_col)

    def handle_missing_values(self, strategy="median", group_col="product_type_name"):
        if strategy not in ("median", "mean"):
            raise ValueError("Choose median or mean")
        df = self.df
        for column in ["detail_desc", "image_mean", "image_std"]:
            groups = df.groupby(group_col)[column]
            if column == "detail_desc":
                modes = groups.apply(lambda values: next(iter(values.mode()), "Unknown"))
                replacements = df[group_col].map(modes).fillna("Unknown")
            else:
                replacements = groups.transform(strategy).fillna(df[column].agg(strategy))
            df[column] = df[column].fillna(replacements)
        return df

    def detect_outliers(self, column="price", threshold=1.5):
        if threshold < 0:
            raise ValueError("Threshold must be nonnegative")
        values = self.df[column]
        low, high = values.quantile([0.25, 0.75])
        margin = threshold * (high - low)
        clipped = values.clip(low - margin, high + margin)
        self.df[column + "_clipped"] = clipped
        self.df["outlier"] = values.notna() & values.ne(clipped)
        return self.df.loc[self.df["outlier"]]

    def clean_data(self, strategy="median", threshold=1.5):
        self.handle_missing_values(strategy)
        self.detect_outliers("price", threshold)
        return self.df

    def summarize(self, columns):
        return self.df[columns].describe().T

    def calculate_rfm(self, customer_col="customer_id", date_col="order_date", amount_col="amount"):
        if amount_col == "amount" and amount_col not in self.df:
            amount_col = "price"
        dates = pd.to_datetime(self.df[date_col]).dt.normalize()
        reference = dates.max() + pd.Timedelta(days=1)
        customers = self.df.assign(purchase_day=dates).groupby(customer_col).agg(
            last_purchase=("purchase_day", "max"),
            Frequency=("purchase_day", "nunique"),
            Monetary=(amount_col, "sum"),
        )
        customers["Recency"] = (reference - customers.pop("last_purchase")).dt.days
        for metric in ["Recency", "Frequency", "Monetary"]:
            ranks = customers[metric].rank(pct=True, ascending=metric != "Recency")
            customers[metric[0]] = np.ceil(5 * ranks).astype(int)
        customers["segment"] = np.select(
            [
                (customers.R >= 4) & (customers.F >= 4) & (customers.M >= 4),
                (customers.R <= 2) & (customers.M >= 4),
                customers.R <= 2,
                customers.R >= 4,
            ],
            ["VIP", "이탈 위험 고액", "휴면", "최근 구매"],
            default="일반",
        )
        return customers
