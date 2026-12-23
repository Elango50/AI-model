import io
import zipfile
from datetime import date

from feeds import nse_bhavcopy, nse_participants

OI = '''"Participant wise Open Interest as on Jan 03,2025",,,,,,,,,,,,,,
Client Type,a,b,c,d,e,f,g,h,i,j,k,l,m,n
Client,1,2,3,4,5,6,7,8,9,10,11,12,13,14
DII,1,2,3,4,5,6,7,8,9,10,11,12,13,14
FII,60264,290258,3,4,5,6,7,8,9,10,11,12,13,14
Pro,1,2,3,4,5,6,7,8,9,10,11,12,13,14
TOTAL,1,2,3,4,5,6,7,8,9,10,11,12,13,14
'''


def test_participants_parse():
    df = nse_participants.parse(OI, date(2025, 1, 3))
    assert list(df.participant) == ["Client", "DII", "FII", "Pro"]
    assert df[df.participant == "FII"].fut_idx_long.iloc[0] == 60264


def _zip(name, text):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr(name, text)
    return b.getvalue()


def test_bhavcopy_parse_old_and_new_formats():
    old = "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,\nHDFC,EQ,1,2,0.5,1.5,1,1,100,1,02-JAN-2019,1,X,\nJUNK,EQ,1,1,1,1,1,1,1,1,02-JAN-2019,1,Y,\n"
    r = nse_bhavcopy.parse(_zip("a.csv", old), {"HDFC"})
    assert list(r.symbol) == ["HDFC"] and r.close.iloc[0] == 1.5
    new = "TradDt,SctySrs,TckrSymb,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol\n2025-01-03,EQ,AAVAS,1,2,0.5,1.7,10\n"
    r = nse_bhavcopy.parse(_zip("b.csv", new), {"AAVAS"})
    assert r.close.iloc[0] == 1.7
