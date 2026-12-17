"""
順張り(トレンドに乗る)買いのバックテスト。今の逆張りルールと過去5年で比べる。

順張りの買い条件(4種類):
  A: 終値が過去20日の高値を更新 + 出来高が平均の1.5倍以上 + 終値が25日線の上
  B: Aの出来高を2倍以上にしたもの
  C: 終値が過去60日の高値を更新 + 出来高1.5倍以上 + 終値が75日線の上
  D: 25日線が75日線を上抜け(直近3日以内) + 出来高1.5倍以上 + 終値が25日線の上
  R(参考): 今の逆張りルール(RSI25以下 + 出来高2倍以上)

買い方: シグナルが出た翌朝の始値で買う。同じ銘柄は、前のポジションが終わるまで買わない。
決済:   損切り・利確は終値で判定。期間の最後まで行ったら、その日の終値で決済。
        決済ルールは2通りで比べる。
前提:   手数料・税金なし。分割調整済みの株価。現在の225銘柄で過去を見るため、成績は実際より良く出やすい。

使い方:
  python backtest_compare.py             # 結果をメールで送る
  python backtest_compare.py --no-email  # 画面に表示するだけ
"""

import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import yfinance as yf

from signal_logic_v2 import OLD_CONFIG, calc_signals

TICKERS_CSV = "tickers_nikkei225.csv"
PERIOD = "5y"
BATCH_SIZE = 50

# (名前, 損切り, 利確, 最大保有営業日)
EXIT_SETS = [
    ("決済X1: 損切-8%/利確+10%/15日", 0.08, 0.10, 15),
    ("決済X2: 損切-5%/利確+15%/20日", 0.05, 0.15, 20),
]

REF_CONFIG = replace(OLD_CONFIG, rsi_buy_th=25.0, volume_spike_th=2.0)


def load_tickers(csv_path):
    df = pd.read_csv(csv_path, dtype={"code": str})
    df["yf_symbol"] = df["code"] + ".T"
    return df


def clean(df):
    df = df.dropna(how="all").copy()
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    return df


def fetch_batch(symbols):
    data = yf.download(
        tickers=" ".join(symbols), period=PERIOD, interval="1d",
        group_by="ticker", auto_adjust=True, threads=True, progress=False,
    )
    result = {}
    if len(symbols) == 1:
        result[symbols[0]] = data
    else:
        for sym in symbols:
            if sym in data.columns.get_level_values(0):
                result[sym] = data[sym]
    return result


def trend_signals(df):
    """順張りの買い条件を4種類まとめて計算する。戻り値: {名前: bool配列}"""
    c, h, v = df["Close"], df["High"], df["Volume"]
    ma25 = c.rolling(25).mean()
    ma75 = c.rolling(75).mean()
    vol_ratio = v / v.rolling(20).mean().shift(1)
    high20 = h.rolling(20).max().shift(1)
    high60 = h.rolling(60).max().shift(1)

    cross = (ma25 > ma75) & (ma25.shift(1) <= ma75.shift(1))
    cross_recent = cross.rolling(3).max().fillna(0) > 0

    a = (c > high20) & (vol_ratio >= 1.5) & (c > ma25)
    b = (c > high20) & (vol_ratio >= 2.0) & (c > ma25)
    cc = (c > high60) & (vol_ratio >= 1.5) & (c > ma75)
    d = cross_recent & (vol_ratio >= 1.5) & (c > ma25)
    return {
        "A 20日高値更新+出来高1.5倍": a.fillna(False).to_numpy(),
        "B 20日高値更新+出来高2倍": b.fillna(False).to_numpy(),
        "C 60日高値更新+出来高1.5倍": cc.fillna(False).to_numpy(),
        "D ゴールデンクロス+出来高1.5倍": d.fillna(False).to_numpy(),
    }


def simulate(df, sig, stop, tp, hold):
    """翌朝の始値で買い、損切り/利確/期間満了で決済。戻り値: [(シグナル日, リターン)]"""
    close = df["Close"].to_numpy(dtype=float)
    open_ = df["Open"].to_numpy(dtype=float)
    n = len(df)
    trades = []
    next_ok = 0
    for i in range(n - 1):
        if i < next_ok or not sig[i]:
            continue
        entry = open_[i + 1]
        if not np.isfinite(entry) or entry <= 0:
            continue
        end = min(i + hold, n - 1)
        exit_idx = None
        for j in range(i + 1, end + 1):
            r = close[j] / entry - 1.0
            if r <= -stop or r >= tp:
                exit_idx = j
                break
        if exit_idx is None:
            if i + hold > n - 1:
                break  # まだ期間が終わっていないものは数えない
            exit_idx = i + hold
        r = close[exit_idx] / entry - 1.0
        # 株式分割などの異常値は除く
        if abs(r) < 0.35:
            trades.append((df.index[i], r))
        next_ok = exit_idx + 1
    return trades


def stats(trades, all_dates_mid, last_year_start):
    if not trades:
        return None
    r = np.array([t[1] for t in trades])
    dates = np.array([t[0] for t in trades], dtype="datetime64[ns]")
    wins, losses = r[r > 0].sum(), -r[r <= 0].sum()
    front = r[dates < np.datetime64(all_dates_mid)]
    back = r[dates >= np.datetime64(all_dates_mid)]
    last = r[dates >= np.datetime64(last_year_start)]
    return {
        "n": len(r),
        "win": (r > 0).mean() * 100,
        "avg": r.mean() * 100,
        "pf": wins / losses if losses > 0 else float("inf"),
        "front": front.mean() * 100 if len(front) else float("nan"),
        "back": back.mean() * 100 if len(back) else float("nan"),
        "last": last.mean() * 100 if len(last) else float("nan"),
        "last_n": len(last),
    }


def fmt(s):
    if s is None:
        return "  該当なし"
    pf = "∞" if s["pf"] == float("inf") else f"{s['pf']:.2f}"
    return (
        f"  件数{s['n']:>5} 勝率{s['win']:5.1f}% 平均{s['avg']:+6.2f}% PF{pf:>5} | "
        f"前半{s['front']:+6.2f}% 後半{s['back']:+6.2f}% 直近1年{s['last']:+6.2f}%({s['last_n']}件)"
    )


def main():
    send_mail = "--no-email" not in sys.argv
    tickers_df = load_tickers(TICKERS_CSV)
    symbols = tickers_df["yf_symbol"].tolist()

    all_data = {}
    for i in range(0, len(symbols), BATCH_SIZE):
        try:
            batch = fetch_batch(symbols[i : i + BATCH_SIZE])
        except Exception as e:
            print(f"取得エラー(バッチ {i}): {e}", file=sys.stderr)
            continue
        for sym, df in batch.items():
            df = clean(df)
            if all(col in df.columns for col in ("Open", "High", "Close", "Volume")) and len(df) > 200:
                all_data[sym] = df
        time.sleep(1)
    print(f"取得できた銘柄数: {len(all_data)}")

    first = min(df.index[0] for df in all_data.values())
    last = max(df.index[-1] for df in all_data.values())
    mid = first + (last - first) / 2
    last_year_start = last - pd.Timedelta(days=365)

    names = None
    results = {}  # (rule, exit_name) -> trades
    for sym, df in all_data.items():
        sigs = trend_signals(df)
        ref = calc_signals(df, REF_CONFIG)
        sigs["R(参考) 今の逆張りRSI25+出来高2倍"] = (ref == "BUY").to_numpy()
        names = list(sigs.keys())
        for rule, sig in sigs.items():
            for ename, stop, tp, hold in EXIT_SETS:
                results.setdefault((rule, ename), []).extend(simulate(df, sig, stop, tp, hold))

    lines = [
        f"■ 期間: {first.strftime('%Y-%m-%d')} 〜 {last.strftime('%Y-%m-%d')}({len(all_data)}銘柄、買いのみ、翌朝の始値で買う)",
        f"■ 前半/後半の境: {mid.strftime('%Y-%m-%d')}  PF=勝ちの合計÷負けの合計(1より大きいと黒字)",
        "■ 注意: 現在の225銘柄で過去を見ているので、実際より良く出やすい。手数料・税金なし。",
        "",
    ]
    for ename, *_ in EXIT_SETS:
        lines.append(f"【{ename}】")
        for rule in names:
            lines.append(rule)
            lines.append(fmt(stats(results.get((rule, ename), []), mid, last_year_start)))
        lines.append("")
    lines.append("※ 過去の結果は将来を保証しません。件数が少ない(30件未満)ものは参考程度に見てください。")
    body = "\n".join(lines)
    print(body)

    if send_mail:
        from notifier import send_email

        send_email("【順張り買いのバックテスト】4種類と今のルールの比較", body)
        print("メールを送信しました")


if __name__ == "__main__":
    main()
