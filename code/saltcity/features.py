"""
features.py — turn each order into a *visit* with the facts a classifier needs.
*(Provided.)*

An order says who, where and when. To guess *why*, you need more: how far the
shop is from the member's home and from their work, whether it was on the way
between the two, what time of day and which day of the week it was. Those
columns are *features* — the raw material for the rules you write in classify.py.

add_features builds the features every classifier needs (the columns below).
Read it: these columns are what your rules in classify.py work with. You may add
your own features here too (a per-member feature, say) — more columns are fine.
"""

import numpy as np
import pandas as pd

from .geo import haversine_km


def add_features(orders: pd.DataFrame, customers: pd.DataFrame,
                 shops: pd.DataFrame) -> pd.DataFrame:
    """One row per order with the member's points, the shop's point and features.
    *(Provided.)*

    `customers` may already carry `home_zip` / `work_zip` (from add_zips); they
    come along. Returns a new DataFrame, in the same order as `orders`, with at
    least these columns besides the order's own:

        home_lat, home_lon, work_lat, work_lon   from customers
        shop_lat, shop_lon                       from shops (lat, lon renamed)
        hour       time of day as a decimal: 7:45 a.m. -> 7.75
        weekday    True Monday-Friday, False on weekends
        has_work   True when the member has a saved Work point
        d_home     km from home to the shop
        d_work     km from work to the shop (missing when no Work)
        detour     km the shop adds to the trip between home and work:
                   d_home + d_work - (home to work)   (missing when no Work)

    How it works: two merges (orders + members, then + shops), then each feature
    is one line on whole columns — no loops.
    """
    visits = orders.merge(customers, on="customer_id", how="left")
    shop_points = shops[["shop", "lat", "lon"]].rename(columns={"lat": "shop_lat",
                                                               "lon": "shop_lon"})
    visits = visits.merge(shop_points, on="shop", how="left")

    visits["hour"] = visits["timestamp"].dt.hour + visits["timestamp"].dt.minute / 60
    visits["weekday"] = visits["timestamp"].dt.dayofweek < 5
    visits["has_work"] = visits["work_lat"].notna()

    visits["d_home"] = haversine_km(visits["home_lat"], visits["home_lon"],
                                    visits["shop_lat"], visits["shop_lon"])
    visits["d_work"] = haversine_km(visits["work_lat"], visits["work_lon"],
                                    visits["shop_lat"], visits["shop_lon"])
    commute = haversine_km(visits["home_lat"], visits["home_lon"],
                           visits["work_lat"], visits["work_lon"])
    visits["detour"] = visits["d_home"] + visits["d_work"] - commute
    return add_best_shop_features(visits, shops, commute)


def add_best_shop_features(visits: pd.DataFrame, shops: pd.DataFrame,
                           commute: np.ndarray) -> pd.DataFrame:
    """Nearest-shop distances and smallest detour across our shops, per visit."""
    ours = shops.loc[shops["kind"] == "ours", ["lat", "lon"]]
    ours = ours.rename(columns={"lat": "o_lat", "lon": "o_lon"})
    points = visits[["home_lat", "home_lon", "work_lat", "work_lon"]].assign(
        commute=np.asarray(commute), row=np.arange(len(visits)))
    pairs = points.merge(ours, how="cross")
    pairs["dh"] = haversine_km(pairs["home_lat"], pairs["home_lon"],
                               pairs["o_lat"], pairs["o_lon"])
    pairs["dw"] = haversine_km(pairs["work_lat"], pairs["work_lon"],
                               pairs["o_lat"], pairs["o_lon"])
    pairs["det"] = pairs["dh"] + pairs["dw"] - pairs["commute"]
    best = pairs.groupby("row")[["dh", "dw", "det"]].min(min_count=1)
    result = visits.copy()
    result["d_home_min"] = best["dh"].to_numpy()
    result["d_work_min"] = best["dw"].to_numpy()
    result["detour_min"] = best["det"].to_numpy()
    return result
