from types import SimpleNamespace
import pandas as pd
from inflation.nowcast.news_decomposition import compute_news


def test_source_dates_are_metadata_not_numeric_news():
    result=SimpleNamespace(item_nowcasts={},item_is_daily_updated={},headline=2.,core=2.,date='2026-09-17')
    yesterday=pd.DataFrame({'electricity_price':[.17],
                            'electricity_price_source_date':[pd.Timestamp('2026-06-01')]},index=[pd.Timestamp('2026-09-16')])
    today=pd.DataFrame({'electricity_price':[.18],
                       'electricity_price_source_date':[pd.Timestamp('2026-07-01')]},index=[pd.Timestamp('2026-09-17')])
    news=compute_news(result,result,{},today,yesterday)
    assert [change.series for change in news.data_changes]==['electricity_price']
    assert abs(news.data_changes[0].delta-.01)<1e-12
