"""
日経225 買いシグナル通知 メインスクリプト (日足・1日1回、大引け後に実行)

新規シグナルは2種類。メールは「逆張り」と「順張り」に分けて載せる。
  逆張り: 日足で「RSI25以下」かつ「出来高が直近平均の2倍以上」(売られすぎを拾う)
  順張り: 「20日高値を更新」かつ「出来高2倍以上」かつ「25日線の上」(上昇の勢いに乗る)
  既に買いのポジションを持っている銘柄は無視する(重複無視。逆張りを優先)。
  順張りは、1日あたりの通知を最大 MAX_TREND_PER_DAY 件(出来高倍率の大きい順)に絞る。
決済アラート: 保有中の銘柄が-8%の損切りライン、+10%の利確ライン、
             または保有期間(約3週間)に達したら通知する。

使い方:
  python main.py            # 通常実行(最新の株価の日付を基準に動く)
"""

import sys
import time
from dataclasses import replace

import pandas as pd
import yfinance as yf

from notifier import send_email
from positions import (
    load_positions,
    save_positions,
    has_open_position,
    open_position,
    check_exits,
)
from signal_logic_v2 import OLD_CONFIG, judge_signal
from trend_logic import judge_trend_signal

TICKERS_CSV = "tickers_nikkei225.csv"

PERIOD = "6mo"
BATCH_SIZE = 50

# 買いのみ・RSI25以下・出来高2倍以上。数字を変えたいときはここを書き換える
# (例: RSI20にすると、通知は減るが、バックテストでは1件あたりの成績が良かった)
CONFIG = replace(OLD_CONFIG, rsi_buy_th=25.0, volume_spike_th=2.0)

# 順張りの通知は、1日にこの件数まで(出来高倍率が大きい順)。0にすると順張りは止まる
MAX_TREND_PER_DAY = 5


def load_tickers(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype={"code": str})
    df["yf_symbol"] = df["code"] + ".T"
    return df


def fetch_batch(symbols: list[str]) -> dict[str, pd.DataFrame]:
    data = yf.download(
        tickers=" ".join(symbols),
        period=PERIOD,
        interval="1d",
        group_by="ticker",
        auto_adjust=True,  # 株式分割を調整した株価(分割で偽のシグナルが出るのを防ぐ)
        threads=True,
        progress=False,
    )
    result = {}
    if len(symbols) == 1:
        result[symbols[0]] = data
    else:
        for sym in symbols:
            if sym in data.columns.get_level_values(0):
                result[sym] = data[sym]
    return result


def main():

    tickers_df = load_tickers(TICKERS_CSV)
    positions_df = load_positions()

    symbols = tickers_df["yf_symbol"].tolist()

    contrarian_signals = []
    trend_signals = []
    latest_prices = {}
    latest_dates = []

    for i in range(0, len(symbols), BATCH_SIZE):
        batch_symbols = symbols[i : i + BATCH_SIZE]
        try:
            batch_data = fetch_batch(batch_symbols)
        except Exception as e:
            print(f"取得エラー(バッチ {i}): {e}", file=sys.stderr)
            continue

        for sym, df in batch_data.items():
            df = df.dropna(how="all")
            if df.empty or "Close" not in df.columns:
                continue

            code = sym.replace(".T", "")
            latest_prices[code] = float(df["Close"].iloc[-1])
            latest_dates.append(pd.Timestamp(df.index[-1]).date())

            # 既に買いのポジションがある銘柄は、新しいシグナルを出さない(重複無視)
            if has_open_position(positions_df, code, "BUY"):
                continue

            name_row = tickers_df.loc[tickers_df["code"] == code, "name"]
            name = name_row.values[0] if len(name_row) else code

            # 逆張りを先に判定する。当てはまったら、順張りは見ない(同じ銘柄を二重に買わない)
            signal = judge_signal(df, CONFIG)
            if signal and signal["type"] == "BUY":
                signal["code"] = code
                signal["name"] = name
                contrarian_signals.append(signal)
                continue

            if MAX_TREND_PER_DAY > 0:
                signal = judge_trend_signal(df)
                if signal:
                    signal["code"] = code
                    signal["name"] = name
                    trend_signals.append(signal)

        time.sleep(1)

    if not latest_dates:
        print("株価を取得できませんでした。", file=sys.stderr)
        return

    # 実行が深夜0時をすぎることがあるので、「今日」ではなく「最新の株価の日付」を基準にする。
    # (同じ日のデータで2回動いても、買いは重複せず、決済も済んでいるので、何も起きない)
    as_of = max(latest_dates)

    # 順張りは出来高倍率の大きい順に、上限まで
    trend_signals.sort(key=lambda s: s["volume_ratio"], reverse=True)
    trend_skipped = max(0, len(trend_signals) - MAX_TREND_PER_DAY)
    trend_signals = trend_signals[:MAX_TREND_PER_DAY]

    for s in contrarian_signals:
        positions_df = open_position(positions_df, s["code"], s["name"], "BUY", s["price"], as_of, "contrarian")
    for s in trend_signals:
        positions_df = open_position(positions_df, s["code"], s["name"], "BUY", s["price"], as_of, "trend")

    positions_df, exit_alerts = check_exits(positions_df, latest_prices, as_of)

    save_positions(positions_df)

    if not contrarian_signals and not trend_signals and not exit_alerts:
        print("シグナルなし、決済なし。")
        return

    body_parts = []

    if contrarian_signals:
        lines = [
            f"[BUY] {s['code']} {s['name']}  終値:{s['price']}円  "
            f"RSI:{s['rsi']}  出来高倍率:{s['volume_ratio']}倍"
            for s in contrarian_signals
        ]
        body_parts.append(
            "■ 【逆張り】新規の買いシグナル(売られすぎ。翌朝の始値で買う想定)\n" + "\n".join(lines)
        )

    if trend_signals:
        lines = [
            f"[BUY] {s['code']} {s['name']}  終値:{s['price']}円  "
            f"20日高値:{s['high20']}円を更新  出来高倍率:{s['volume_ratio']}倍"
            for s in trend_signals
        ]
        title = "■ 【順張り】新規の買いシグナル(上昇の勢い。翌朝の始値で買う想定)"
        if trend_skipped:
            title += f"\n   (ほかに{trend_skipped}件ありましたが、出来高倍率の大きい{MAX_TREND_PER_DAY}件に絞っています)"
        body_parts.append(title + "\n" + "\n".join(lines))

    if exit_alerts:
        label = {"contrarian": "逆張り", "trend": "順張り"}
        lines = []
        for a in exit_alerts:
            ret = "-" if a["return_pct"] is None else f"{a['return_pct']:+.2f}%"
            tag = label.get(a.get("strategy", ""), "")
            tag = f"[{tag}] " if tag else ""
            lines.append(
                f"[{a['reason']}] {tag}{a['code']} {a['name']} ({a['type']})  "
                f"エントリー:{a['entry_price']}円→現在:{a['exit_price']}円  リターン:{ret}"
            )
        body_parts.append("■ 決済アラート(損切り/利確/保有期間終了)\n" + "\n".join(lines))

    body_parts.append(
        "※ 逆張り: 日足でRSI25以下かつ出来高2倍以上。\n"
        "※ 順張り: 20日高値を更新、出来高2倍以上、25日線の上。\n"
        "※ 損切り-8%、利確+10%、保有は約3週間(どちらも同じ)。\n"
        "※ 過去の結果は将来を保証しません。売買はご自身の判断で行ってください。"
    )
    body = "\n\n".join(body_parts)

    subject_parts = []
    if contrarian_signals:
        subject_parts.append(f"逆張り{len(contrarian_signals)}件")
    if trend_signals:
        subject_parts.append(f"順張り{len(trend_signals)}件")
    if exit_alerts:
        subject_parts.append(f"決済{len(exit_alerts)}件")
    subject = "【株シグナル通知】" + "・".join(subject_parts)

    send_email(subject, body)
    print(f"逆張り{len(contrarian_signals)}件、順張り{len(trend_signals)}件、決済アラート{len(exit_alerts)}件")


if __name__ == "__main__":
    main()
