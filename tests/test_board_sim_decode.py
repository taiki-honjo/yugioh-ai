"""Tests for scripts/board_sim_decode.py（盤面シミュレーターの共有 URL の復元）。標準ライブラリだけで動き、通信・Node.js・cards.cdb は使わない。"""
import base64
import contextlib
import io
import json
from pathlib import Path
import sqlite3
import struct
import sys
import tempfile
import unittest
from unittest import mock
import zlib

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import board_sim_decode as M  # noqa: E402

ROZE, SHIZUKU, LINKAGE, ZERO, LEMNIS = 37351133, 90673288, 9726840, 76072561, 34433770

# 公開サンプル「閃刀姫」の d=、そのカードのサイトの台帳、エンジン 20261229-e1b38a13 で再生した記録（board_sim_replay.mjs の出力）
SAMPLE = (
    'm8G40cjAyMzQyMhSN9Uwydgi0dB4wR0GjXOMqVO1zjH2vjiNRDBZvrsLIRgtPlw8xzqn8y-EYJiSXYFEMBYdP4RMNJnLQYmzzyqhxJfZy84x8Wa9ghJSvPbI'
    'xG-WR-eY5ZbdOcd8-Fo_EsFiuC8fiWC905qBRDDcU16PRLCeMdo0_xxD40Sdcwx7u-zOMdZNPnyO-WDj7XPMR7f8RSJYqlZynmPpOFaITKxxuHuO1epZxznW'
    '9AlA4l5m6ESw36dMBCuYAOQBXT7hDoMow2QGFoZzDGwMjJMYQWxWdiCD6z-QycEAFIEKAsU4YGIghQA'
)
LEDGER = [
    (8491308, 0, 67108897, '閃刀姫－ハヤテ', 1),
    (9726840, 0, 65538, '閃刀起動－リンケージ', 1),
    (12421694, 0, 67108897, '閃刀姫－カイナ', 1),
    (14558127, 0, 4129, '灰流うらら', 1),
    (20508881, 0, 65538, '絢嵐たる見神', 1),
    (23434538, 0, 33, '増殖するＧ', 1),
    (24299458, 0, 65538, '禁じられた一滴', 1),
    (25072579, 0, 67108897, '試号閃刀姫－アマツ', 1),
    (25311006, 0, 2, '三戦の才', 1),
    (26077387, 0, 33, '閃刀姫－レイ', 1),
    (30271097, 0, 65538, 'Ｔｈｅ Ｆａｌｌｅｎ ＆ Ｔｈｅ Ｖｉｒｔｕｏｕｓ', 1),
    (32807846, 0, 2, '増援', 1),
    (34433770, 0, 65538, '閃刀亜式－レムニスゲート', 1),
    (35261759, 0, 2, '強欲で貪欲な壺', 1),
    (37351133, 0, 33, '閃刀姫－ロゼ', 1),
    (50005218, 0, 524290, '閃刀空域－エリアゼロ', 1),
    (52340444, 0, 65538, '閃刀機－ホーネットビット', 1),
    (63013339, 0, 67108897, '閃刀姫－カメリア', 1),
    (63166095, 0, 2, '閃刀起動－エンゲージ', 1),
    (63288573, 0, 67108897, '閃刀姫－カガリ', 1),
    (70368879, 0, 2, '成金ゴブリン', 1),
    (75147529, 0, 67108897, '閃刀姫－ジーク', 1),
    (76072561, 0, 67108897, '閃刀姫＝ゼロ', 1),
    (78397661, 0, 8225, '黒き竜のエクレシア', 1),
    (87746184, 0, 97, '烙印竜アルビオン', 1),
    (90673288, 0, 67108897, '閃刀姫－シズク', 1),
    (94145021, 0, 33, 'ドロール＆ロックバード', 1),
    (97268402, 0, 4129, 'エフェクト・ヴェーラー', 1),
    (98338152, 0, 65538, '閃刀機－ウィドウアンカー', 1),
    (98462037, 0, 67108897, '閃刀姫－アザレア', 1),
]
TRACE = json.loads(zlib.decompress(base64.b85decode(
    'c-rmV?QYx18HV9=@o)c_At{Q=sRY47;zt`an*@$`QFM`WFR2fQLrWyb&%8zDy}1ZtW$jxMMGdJTFZi#Ar?&p~)cp9Z?Yg#p{_*hP`RR}L@!|8=&(ELtUmiYu'
    '{Oh4<>wi6bc*xyp=?*S;g>%_{w<$Ny_y08fsWN~5hRlVFfBC99{(N!zm%0kSZQ8F7ZB;erz903A@aMA0{WP`PjQ?KM&y4$d`hL^2ZN5AHxbJV@?EAO&edqG('
    '{P;KhYnKJDW%M%bcTKh1ogRaC<>>KG@1wf0UB&db>HFKNJnV{du}Z&wg8t69zfa$<vwFMD&fCwyxL+IhoAiC(=G*GhZ_j;a)bG;wx4X8i&*PhS2HWSj@6-49'
    '<?e9a7kQthUq9`>-1pnf@lpFc{o@b%Mf!f;^}B%mxxY!jeu92!+}|3!zL_ifuTTBU_+O>#H}$^s?eU+zHyHn`t|{yM+~22PKSBRs+^^I3%kI$T{&+OyePi5j'
    'jr#`Ue_2(V^D$&Ue5T(%gT6QJX9oM1F3X$tbbOT^kN<u6jV?T1e|6VYf7H6RUl{i{>HCK)&+5ziFGqcU<MT`8@%cEBZIzLEMZYrc?~MC<<Nm?8UmN!u<9=)0'
    '?`-?IGwyrierDXyjr)ahe`DM)jr+#qe{MYf=f>lIo?!fcczpQh{%dn(rg$_{IsDnHGnM^4{r;bCU)%n!UJ{Xi_lX~3VwC#F)BevP)qnZa{{HRHwmIEs|NZ>5'
    'zczJV?|kK78kecb!nx~Hlb0i(>591d(YLMkhvuC0GkyQIex2{~Z9Dw*@MLcHGxxTBbEtehOqw5`O!|J;9Ey5#?iVxbr%2G>828KceYe~1w)@k{8BLuhTmM^M'
    '_n*Gb{pxmqdPb>n;YW&9{he`tpT6HTh1=KX{$c26!FX`%qfuS-&vx|p&8d^BE&CyVbL{tr&ZT!(``P5HOLzJ_UiWvd+@AZ*%=VeRZTs15%3c4_^we+l?epR1'
    '<IU5Yqm}KY2|mBD8}_HuoTmNExSt#M3*-LAxL+Fgx5oX-xW6;*?~VHh<9==2Z;bn`alf<ed*kun8;}3qc>MRq<G(i^|Gn|}?~TWQZ#@2c<MH1ckN@6y{P)J='
    'zc(KLz47?(jmLj)JpO0K<9}v6{%6MHe`Y-XXU5}yW<369#^ZlxJpO0K<9}v6{%6MHe`Y-XXU5}yW<369#^ZlxJpSj#<9}{E{^!Qye{MYf=f>lIZan_y3C921'
    'r`bl|c|6T#_)N0nT#98sGw$cc{X*~G{b|l$Pv~@-({6>IPIH>}Gvj`4+%Js#8{>Xy+}|4aE93soxW6~<AB_98albL{CpdI|`1z^dA3V3;e;i%s_or{ae}5i!'
    '4Ts@-CRgdW8~=8!^@IMtuG{a=!!F<?MqdEw$No+Z-}X-pcoaP9z@u0D;L(NmFL-pe4<3!^gGa%mN*_E59*yjSM;H3w(fR!gcoaOEst+Cok1BoeD0o!qgGa%m'
    '3k!G@JnF7bZG%S*``}UVD0o!bKEb1j`ruLUsL}_If=87;coaOU^ueRxQKb(a1&=Cy@F;jx>4QhXqe>q<3LaJZ;8E~snm%|GJi2~`gGU$p;8F0X(g%;e2Ru5Q'
    '=zKw=$Fs`5b=`3RgaSeVp+X-Jy72x5gwFN>p%HyRC?Hhn1403zk$phuLLU%1zkdOQ0zy;u0il3Ur4I-NgerYNC?IrU`E{mxbS5*eMt9l-la|H#z)qU9e6;{W'
    '9WWFanx+p7jpzeIfuU;_V5r^)h5|#CJ}?v*D)fP&z)-0V3<ZWNePAdsROtglfuTwt7zzwk`oK_NsL}_90z=dEfuX?As6H?h7^?Jvp}<h3ZvaD&zfH8?^25tf'
    '!iz`3OFhC1C&J4d!iy3nr+|aU0zrkKLQsW11a;y43qhUjLr^375L5`N(ubfzP$T;g)P+6-b$<T>L4}~E>O)W=s7fD#3PDx+5L5{2!U92sph8e@_aUed)W|*r'
    'b$<OoP~X^xph8fUJ_Hqls`MeK5LBfPL4}|yeF!Q9Rp>)dA*fOxf(k)Z`VdqIs?vv`LQqpY69}q<ph8en_93VcRHY9=g`h6&P^Q0|bbmQ88UCAIq5~C$ib6%D'
    'K2&t!{R<VH?L$Q)`cP4*sM3duLPaC{P|<}xRCIp-0u_adrs_jQp`uD3Dhd@<`cP4*=)!W9ivE9{+q^x6dOXP3s8gsA(d$#&5K+TEL=++l5tX)2h-jidL=+;b'
    '^dX`UQKb(Ng@`JBh$uu<=|e;zqDmhk3K3QM5K)Mz(uasbM3p{76e60Y4-tiku3zC0(ZxPQ6e6nhA)@b(h#s$a-gT!15DEwdgbIB?=)(IK5IWljghuoMp@2}O'
    '4+sT>M)m=r3w=Q7{Qd<H3J6Wr2ZRDbl|CR85UTV6p@7hZMFOGI-!b}&6!qV+dHEfqZze^rCi{S=SJn#fG;JSvx-bL*PuKT>r}Hqh0fw&b14DtKN*@>s3|0ET'
    'P++Li2ZjPel|C>O7%KFEp}<h74-5r{Dt%xmFjVOSLxG_wo(VA20YibIDf_@sV5rguh5|#Eb|@1V+OP9rDZ|S}!izh?OEJO=8^X&FCKn9^_YOJ*oq|q<KInAe'
    '{R=vs?SoDu`k+(LsnQ3Xf=(m*pwopu=yZPn0y+hqrs{)EL8nR|bP76E`k+(L>B0g!1)YLUCsWX%)7c>ibh^F|It87k>Vr-}r%E4m3OZH#pi|JP(g&S_PL)3B'
    '6m%-|L8qWosSi2@ohp6MDd<$`gHA!GDV_=F)PYVxrz!iOQ_!i>2c3dWmv$&qbXvc@;O6opvrP2k@H2T<Rgc-@<;zdl(Zqf1D0b8dee5W9ROw?!v7?cF?C8S!'
    '$BwS=V@I*0N*_Cl9mS5?^|7PaQK63=#g0mS>?n5h<-uV`v7^}0*gkd?I~v)?j!t%A*wHk7>?n3r>0?K+qe>q;iXBz@*ir1L(#MWsN0mNy6g#T)v7^{grH>uO'
    'jw*fZD0VbWA3KU2UBAMyql<m)D0WooV@Kbg9qld$CaxJ@6+MjA!EHae-H(OitMG@hE4W=uZueuuSTzjq<*}j|-g{%!GQ3xU+x@mZRcpcR!{m1VTJtMXVXiP&'
    'p?~kpHDH`D*Lfz|7&Fw?mZ82dS1X3<j2WsoW~iAlL(PpDYGKSo?~u6$40UVFP%C4Gx-({?cgS1=#tCzsWt_e<W}<h<Tm#0L88gv4WUc{2-54`eW99^Ng}F+7'
    'm@CXx>BC%Mu1bHGlA+GbG@Z_ii$_{8*PBzdFxQwq%r&A9bA`D^_F=A*9T&_sO&{h8b5;5<SD35Phq=OBl|IZB=Bo5zt}s`n4|9dNDt(wM%vI^bTw$(CALa^k'
    'P1A?D!d%y{aG2|2ALa^kRr)a3cgI})=>JWZSJwu)m)!t-6h1oBhmX$o;iD0K_$YidvJW4f@54tI)<1l7eIGsw9~JuWQTQl))UXd9g^wzI_$Yi->BC3iqcQgc'
    'AH6<R3m=W?!$%|f@KN|^WFI~{*>S-~)AZq^@KL1?ABB%9efTJRRO!P<;iF0)J_;XI`tVWssM3dz!bg=pd=x&a^x>oM(KLPdD13DN3Wtv__Ti)OQKb(bg^xP;'
    'D0~z?D)r%`5q<b5d^EBTAD!>RM;F#Vd~|&uJ_;Wd`tVWsD16kg4<Ch(Dt-7Ud{pVfN8zI}_XHokK2-}Jjp@TjBl_@B_-JGwK04WP!AH~d;iK?Tr4Jv4k1Bom'
    'D121u!$;wxN*_K7A65GBQTV9RhmXQXl|FnFKC1NLqwvu*efTJRbo~m4k1qD%qwrCs4<CJheDrv|PuI1s>z7#=`f<0-%BpaW{_*_PC#-1VK2{Vf>V!U46e}9L'
    '{a{6B`&iM4K2{Vfs`Rm<SW%^q6~&4=p^p{CiYk4qC{|SIV@0u|N<XO;y-&-T7o&$z2lHdY4{g-r!|Cx7R&@CzJXUmJ3K}aqJH%l{*Y~laSkY8{tSDAg>0?E)'
    'qDmhtiWOD*SW&E~(#MKoMTI_A6e}wAv7%T}rH>WGiYk4qC{{GZGr@{FtSDAAWgjbw6;=9JQLO0F4rO9RU3WP!aejJX55H0rCJGZ3`Y_RmK1>uQ8rg@5&i7%W'
    '3+o>yy1ow+g^3D%m?%sXCTiG+iNZvcK1>uQs`O!^e{Uu_bKViYdHW;K%bdGEPNJ%q79M(i>Kq<w*oTM0L*b$DP<W``hlj#Ll|DQa9;)==q3}?p4-bWhDt&k;'
    'JXGn!L*b!HA07%175eZ{c&OBehpz3zL*b$8S2#R$u@4W0hbnz|=zHd&yXh(C=_&5%DfQ_k0@F(prk6lWFX?!73CZM=6?iH<6`m^e;i(aQcq%+KvJX$4@556U'
    ');~OTeIK3*PZj#`RCp>p)vymwg{LZgcq%+q>BCduspG%lscWWC;i+%y!&4*r@KkteWFMY78CT({Y5MR~c&gHer@~W}K0Fnks`TNh@KmJ_Plcx{eRwK7Rq4Z1'
    ';i*a=o(fM@`tVeEYMMSg6`s0&g~L-9`|wnFs?vw2zB`_JJnQRs-Dv@Y0zv_yLLU$s(FcSALL>Wt(D^<fbYcAiLf7{Jp@2}K4+sT>0zwV@fKWiF(g%bBLX|!s'
    '^zRKq^J?_qnlV}G|7?y2Xji5l*OR4Ji|HB7dxxR7rwaY>!?M8zo?d-ffTzII@O^jZ@HBv-dt(@SFovNuFm!bv7zzwk`oK_NsL}_90z;KPFccW7^nszkP@xYD'
    '1%^s}U??zD=>tQ7p-LYZ3Jgv0On{*d7zzwc*$0LKLzO--6d1a+Lz({G()#rUJx%j6+}~!RAGf93W}DJK`p3(cpRl8e``A(Js1y3wQS4~!_JbXr?PEtH`q)wI'
    'sM5!dVn>xeb`(46gg$l@JF4`tqu5cUj~&I1Dt+uIc67~DA$ByTj~$KZV@I*0*iq~#c2w_UN3o+yA3KU2Rr=Ub?5NVmj$%iZK6Vs4s`Rm=*iogA9mS3cee5W9'
    'RO(|#*Y>fa*wOVX96P$$$Btr0l|FX#{n^p(a$w?`@m1HuSRLH<liU4RIKIk%7`uYo#pHHBHjLH8@LnD(jp4mFRx`tUCAi&h+kuMPPi`N^w@;VC@GDYbt}s`j'
    '4|9#^!(3smk^OsTt^woBjhW~jGS`5imc|TqYs^q9V<vis%r#(~FxPp8+S)SFdt|Nw<MhT%^bVP8z)%ZghHA{5V6HG%sSk67xhj2_E6i2tS1B3l%qP{;d23xU'
    '!d$OUrNUg#s|x1&`elK+!d%1m9n2Nx8oR(;^*+oM=Bo5zt}s`j4|9dNN`06s%vI^bTw$(CALa^kRr)Yjn5)u<xx!qPKFk&7nx+qPg}FxcVXiP&r4Mt3xhj1F'
    '=ITfPZ@Rp?_Q<{L2H>Oc(V0GcbhZy4jp)Ni;iHj#_-I5QJ_;XI`tVWssL+Rx!bf9Y-=Gg4g^wzI_$Yi->BC3iqe>q>dTr_vJ_;WlPqD&B)Ar$`3qv$~bbkAU'
    'kA~wOd^AlTJ_;XI`tVWssM3dz!bg=pd=x&a^x>oMQKb(bg^wzI_$Yi->BC3iqe>q>3Lj0=hmXQX*ROE+=wcr}3LjPa@KN}vgO9>T;iFO?J{r-7kHSYI`|#0-'
    'K715Ds`TNb@KK=;ABB&`zP>>pJ_;XI`tVWssM3dz!bg=peDvDXBYYG-I-X*MkEZRzM;C@@_~`uh2_Fr|J@{yvK715Ds`TNb@KL1?ABB%9efTJRRO!P<;iF0)'
    'J_;XI`tVWssM3dz!bg=pd=x&KrVk&5kFH<g@X^ISd=x&a^x>oLkB=TN7wNjzb^S66LqFz4k>}g3d-RW&FF&D06Zg@gXi+Eh(V}S4*zE@`I@?E!M)c95Xwk?%'
    'T6Ce07M&me(V}S4RDHB4T2$$yMbV;4A1#U&U08md{=HAlnHQsnPzRr{hX*GU#_3(7MbV;@*8?qjWBs5-(V`A5iWYTfQM9PuM~k9Gl|EV&Evod<qG(a2j}}FX'
    '3VpOFT2$(zMbV;4A1#U&Rr+XAv}lTFf);gXQM72vK3Wtls`SyKXwjt|%2bP9c2UFbHlJQhGQD_Zda(?@coa$sC6)S6(uh8k6iOP|hmuD0p`=h!r4J>Ak_vq&'
    'DU>w!^$q$^QYfj?hmt}`l|GadN~-jsq)^hCk6KXDH$5*X>CzN8lyr88hLX;2pHR|p+=G&)=|f4Oq)H!33MEzgP*NzV(ua~lNtHg76iTY}p`=h!r4J>Ak}7>D'
    'DU?*{LrI~eY5Gu7DCznY4kcaeLrI~eN*_x4zA34Hbuo#bUcMsJ(SWuMn^fXU#{-(`jcMu~($Sz_7}L~^F-<LvY3kOPrdGx@b!SXdp`-Kt#+atI#x%9FrKuKl'
    'H0XO{nwlBY)ZCb+-XR?g`lT^V-5S%>%9y6!Asr3+(9!vRYfMw`kd6j@Z%k9~kd6lZ!kDIRjA<%#6gsN(p`*}Ir4Jp2jw*fQ@ju@|Qxl%^{9n`2UsD06xp!zM'
    'wDa254(&|4{-K@ki+0{7`KNQXD#?eACh9{+p`%J4Itm?C`p{A6sM3dyLPwQ8bQC(O^r55BQKb(Zg^ntH=qPkl=|e}MqiOokQRwLU6%HL;>_bPPqe>q-`Y!0`'
    'r^kn{{doP`#gBgd<I9(y{{?##3kC'
)))


def pack(v):
    """テスト用の最小の MessagePack 書き出し。"""
    if v is None:
        return b'\xc0'
    if isinstance(v, bool):
        return b'\xc3' if v else b'\xc2'
    if isinstance(v, int):
        return bytes([v]) if 0 <= v < 128 else b'\xd2' + struct.pack('>i', v) if v < 0 else b'\xce' + struct.pack('>I', v)
    if isinstance(v, float):
        return b'\xcb' + struct.pack('>d', v)
    if isinstance(v, str):
        return b'\xda' + struct.pack('>H', len(v.encode())) + v.encode()
    return b'\xdc' + struct.pack('>H', len(v)) + b''.join(map(pack, v))


def encode(value, tail=b''):
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return base64.urlsafe_b64encode(c.compress(pack(value)) + c.flush() + tail).decode().rstrip('=')


def share(**over):
    v = {'version': 1, 'engine': '20261229-e1b38a13', 'memo': '', 'main': [ROZE, LINKAGE], 'extra': [ZERO], 'hand': [ROZE],
         'goal': [[ZERO], [], [LEMNIS], []], 'route': None}
    v.update(over)
    return list(v.values())


def card(code, location, sequence, tail=b'', controller=0):
    return struct.pack('<IBBB', code, controller, location, sequence) + tail


def u32(*v):
    return struct.pack(f'<{len(v)}I', *v)


def cdb(folder):
    path = Path(folder) / 'cards.cdb'
    con = sqlite3.connect(path)
    con.execute('CREATE TABLE datas(id, alias, type)')
    con.execute('CREATE TABLE texts(id, name, desc, str1, str2)')
    con.executemany('INSERT INTO datas VALUES(?,?,?)', [(ROZE, 0, 33), (ROZE + 1, ROZE, 33), (100, ROZE, 33)])
    con.executemany('INSERT INTO texts VALUES(?,?,?,?,?)', [(ROZE, 'DBのロゼ', '', '一つ目', ''), (ROZE + 1, '絵違いロゼ', '', '', '')])
    con.commit()
    con.close()
    return path


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch.object(M, 'find_cdb', return_value=None):
        code = M.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class MsgpackTest(unittest.TestCase):
    def test_types(self):
        for raw, want in ((b'\x7f', 127), (b'\xff', -1), (b'\xe0', -32), (b'\xcc\xff', 255), (b'\xcd\x01\x00', 256),
                          (b'\xce\x05\xbd\x2b\x12', 96283410), (b'\xcf' + b'\0' * 7 + b'\x09', 9), (b'\xd0\x80', -128),
                          (b'\xd1\xff\x00', -256), (b'\xd2\xff\xff\xff\xfe', -2), (b'\xd3' + b'\xff' * 8, -1), (b'\xc0', None),
                          (b'\xc2', False), (b'\xc3', True), (b'\xca\x3f\x80\0\0', 1.0), (b'\xcb\x3f\xf0' + b'\0' * 6, 1.0),
                          (b'\xa3\xe3\x81\x82', 'あ'), (b'\xd9\x01a', 'a'), (b'\xda\0\x01a', 'a'), (b'\xdb\0\0\0\x01a', 'a'),
                          (b'\xc4\x02ab', b'ab'), (b'\x92\x01\x91\x02', [1, [2]]), (b'\xdc\0\x01\x05', [5]),
                          (b'\xdd\0\0\0\x01\x05', [5]), (b'\x81\xa1a\x01', {'a': 1}), (b'\xde\0\x01\xa1a\x01', {'a': 1})):
            self.assertEqual(M.unpack_msgpack(raw), want, raw)

    def test_broken(self):
        for raw in (b'', b'\xce\0', b'\x92\x01', b'\x01\x02', b'\xc1', b'\xd4\0\0', b'\xa1\xff', b'\x91' * 40 + b'\x01',
                    b'\xdd\xff\xff\xff\xff', b'\x81\x90\x01'):
            with self.assertRaises(M.ShareError, msg=raw):
                M.unpack_msgpack(raw)


class ShareTest(unittest.TestCase):
    def test_sample(self):
        want = M.decode_share(SAMPLE)
        self.assertEqual((want['engine_version'], len(want['main']), len(want['extra']), want['hand'], len(want['route'])),
                         ('20261229-e1b38a13', 40, 15, [ROZE], 21))
        self.assertEqual(want['goal'], {'field': [ZERO], 'hand': [], 'grave': [LEMNIS], 'removed': []})
        self.assertIsNone(want['zones'])
        for form in (f'd={SAMPLE}', f'?d={SAMPLE}#result', f'https://yazirusis.com/yugioh_board_sim/index.html?d={SAMPLE}#result',
                     f' https://yazirusis.com/yugioh_board_sim/?x=1&d={SAMPLE} ', SAMPLE + '==', f'{SAMPLE}#result'):
            self.assertEqual(M.decode_share(form), want, form[:40])

    def test_zones_and_no_route(self):
        got = M.decode_share(encode(share(goal=[[ZERO, LEMNIS], [], [], [], [5, 12]])))
        self.assertEqual((got['zones'], got['route']), ([5, 12], None))

    def test_rejects(self):
        cases = {
            'バージョン': share(version=2), '要素の数': share()[:7], '文字列ではありません': share(engine=3),
            'メイン': share(main=[-1]), 'EX': share(extra=[1.5]), '初手': share(hand=None), '目標盤面': share(goal=[[], [], []]),
            'ゾーン指定': share(goal=[[ZERO], [], [], [], [13]]), '1 対 1': share(goal=[[1, 2], [], [], [], [3, 3]]),
            '手順の 1 番目': share(route=[0, [256]]), '手順の 0 番目': share(route=['x']), '手順）': share(route=5), '配列では': 5,
        }
        for message, value in cases.items():
            with self.assertRaisesRegex(M.ShareError, message):
                M.decode_share(encode(value))
        with self.assertRaisesRegex(M.ShareError, 'バージョン'):
            M.decode_share(encode(share(version=True)))

    def test_broken_wrapping(self):
        for text in ('', 'https://yazirusis.com/yugioh_board_sim/index.html', 'https://x/?q=1', 'd=', 'd=a&d=b', '!!!', 'あ', 'AAAAA',
                     SAMPLE[:100], encode(share(), b'zz')):
            with self.assertRaises(M.ShareError, msg=text[:30]):
                M.decode_share(text)
        with mock.patch.object(M, 'MAX_RAW', 50), self.assertRaisesRegex(M.ShareError, '大きすぎ'):
            M.decode_share(SAMPLE)


class PromptTest(unittest.TestCase):
    def ask(self, raw, response):
        return M.interpret(M.parse_prompt(raw), response)

    def test_idle(self):
        raw = (b'\x0b\0' + b'\x01' + card(1, 2, 0) + b'\x02' + card(2, 64, 3) + card(3, 2, 1) + b'\0\0' + b'\x01' + card(4, 2, 2)
               + b'\x01' + card(5, 4, 6, u32(81)) + b'\x01\x01\0')
        for response, kind, code in ((0, 'summon', 1), (1, 'special_summon', 2), (65537, 'special_summon', 3),
                                     (4, 'set_spell_trap', 4), (5, 'activate', 5)):
            got = self.ask(raw, response)
            self.assertEqual((got['type'], got['card']['code']), (kind, code))
        self.assertEqual(self.ask(raw, 5)['card'], {'code': 5, 'controller': 0, 'location': 'mzone', 'sequence': 6, 'description': 81})
        self.assertEqual([self.ask(raw, r)['type'] for r in (6, 7)], ['to_battle_phase', 'end_turn'])
        for bad in (65536, 2, 9, -1, [1, 0]):
            with self.assertRaises(M.RouteError, msg=bad):
                self.ask(raw, bad)

    def test_chain(self):
        raw = b'\x10\0\x01\0' + u32(0, 0) + b'\0\x01' + card(7, 16, 4, b'\0') + u32(113)
        self.assertEqual(self.ask(raw, -1), {'type': 'pass'})
        got = self.ask(raw, 0)
        self.assertEqual((got['type'], got['card']['code'], got['card']['forced']), ('activate', 7, True))
        with self.assertRaises(M.RouteError):
            self.ask(raw, 1)

    def test_cards(self):
        two = b'\x02' + card(1, 1, 0, b'\0') + card(2, 0x84, 3, b'\x01')
        for message in (15, 20):
            got = self.ask(bytes([message, 0, 1, 1, 2]) + two, [1, 1])
            self.assertEqual(got, {'type': 'select_cards', 'cards': [
                {'code': 2, 'controller': 0, 'location': 'mzone', 'sequence': 3, 'overlay': True, 'overlay_sequence': 1}]})
        raw = b'\x0f\0\x01\x01\x02' + two
        self.assertEqual(self.ask(raw, -1)['type'], 'cancel_selection')
        for bad in ([1, 2], [2, 0], [2, 0, 0], [], 0):
            with self.assertRaises(M.RouteError, msg=bad):
                self.ask(raw, bad)

    def test_unselect(self):
        raw = b'\x1a\0\x01\0\x01\x02' + b'\x01' + card(1, 4, 0, b'\0') + b'\x01' + card(2, 4, 1, b'\0')
        self.assertEqual([self.ask(raw, [1, 0])['type'], self.ask(raw, [1, 1])['type'], self.ask(raw, -1)['type']],
                         ['select_cards', 'unselect_cards', 'finish_selection'])

    def test_sum(self):
        raw = b'\x17\0\0' + u32(8) + b'\0\x02' + b'\x01' + card(1, 4, 0, u32(1)) + b'\x02' + card(2, 4, 1, u32(7)) + card(3, 4, 2, u32(7))
        got = self.ask(raw, [2, 0, 1])
        self.assertEqual(([c['code'] for c in got['mandatory']], [c['code'] for c in got['cards']]), ([1], [3]))
        with self.assertRaises(M.RouteError):
            self.ask(raw, [0])

    def test_place(self):
        raw = b'\x12\0\x01' + u32(0)
        for response, location, zone in (([0, 4, 0], 'mzone', 0), ([0, 4, 6], 'mzone', 6), ([0, 8, 0], 'szone', 7), ([0, 8, 5], 'szone', 12)):
            place = self.ask(raw, response)['places'][0]
            self.assertEqual((place['location'], place['zone']), (location, zone))
        self.assertEqual(len(self.ask(b'\x18\0\x02' + u32(0), [1, 4, 0, 1, 8, 2])['places']), 2)
        for bad in ([0, 4], [0, 2, 0], [0, 4, 7], [2, 4, 0], [0, 4, 0, 0, 4, 1], 3):
            with self.assertRaises(M.RouteError, msg=bad):
                self.ask(raw, bad)

    def test_small_prompts(self):
        for raw, response, want in (
                (b'\x13\0' + u32(9) + b'\x05', 4, {'type': 'select_position', 'code': 9, 'position': 4}),
                (b'\x0d\0' + u32(30), 0, {'type': 'no', 'description': 30}),
                (b'\x0e\0\x02' + u32(16, 17), 1, {'type': 'select_option', 'index': 1, 'value': 17}),
                (b'\x8f\0\x02' + u32(3, 4), 0, {'type': 'announce_number', 'index': 0, 'value': 3}),
                (b'\x8e\0', 89631139, {'type': 'announce_card', 'value': 89631139}),
                (b'\x8c\0\x01' + u32(255), 2, {'type': 'announce_race', 'value': 2}),
                (b'\x19\0\0', -1, {'type': 'sort_default'}), (b'\x0a\0', 3, {'type': 'end_turn'})):
            self.assertEqual(self.ask(raw, response), want)
        self.assertEqual(self.ask(b'\x0c\0' + card(9, 4, 0, b'\0') + u32(221), 1)['card']['code'], 9)
        self.assertEqual(self.ask(b'\x19\0\x02' + card(1, 1, 0) + card(2, 1, 1), [1, 0])['order'], [1, 0])
        self.assertEqual(self.ask(b'\x16\0' + struct.pack('<HH', 1, 2) + b'\x01' + card(1, 4, 0, b'\x03\0'), [2, 0])['counts'], [2])
        for raw, response in ((b'\x13\0' + u32(9) + b'\x05', 3), (b'\x0d\0' + u32(30), 2), (b'\x0e\0\x01' + u32(1), 1), (b'\x0a\0', 0)):
            with self.assertRaises(M.RouteError):
                self.ask(raw, response)

    def test_unknown(self):
        for raw in (b'\x63\0', b'\x0c\0\x01', b'\x0b\0\x01' + card(1, 3, 0) + b'\0' * 5):
            with self.assertRaises(M.RouteError):
                M.parse_prompt(raw)


class CardsTest(unittest.TestCase):
    def test_cdb(self):
        with tempfile.TemporaryDirectory() as d:
            path = cdb(d)
            with mock.patch.object(M.sqlite3, 'connect', wraps=sqlite3.connect) as connect:
                cards = M.Cards(path, [(ZERO, 0, 1, '台帳のゼロ', 1), (ROZE, 0, 33, '台帳のロゼ', 0)])
            self.assertTrue(connect.call_args.args[0].endswith('?immutable=1') and connect.call_args.kwargs['uri'])
            self.assertEqual([cards.name(c) for c in (ROZE, ZERO, 999, 0)], ['DBのロゼ', '台帳のゼロ', '999', '不明なカード'])
            self.assertEqual([cards.canonical(c) for c in (ROZE + 1, 100, 999)], [ROZE, 100, 999])  # 離れた同名扱いは別カード
            self.assertEqual([cards.description(ROZE << 4 | n) for n in (0, 1, 9)], ['一つ目', None, None])
            self.assertEqual(M.find_cdb(str(path)), path)
            with self.assertRaises(M.ShareError):
                M.find_cdb(d + '/none.cdb')


class TraceTest(unittest.TestCase):
    """実際のエンジンの記録を使った、手順全体の復元。"""

    def setUp(self):
        self.share, self.cards = M.decode_share(SAMPLE), M.Cards(None, LEDGER)

    def test_steps(self):
        route = M.describe_trace(self.share['route'], TRACE, self.cards)
        self.assertEqual(route['status'], 'complete')
        self.assertEqual([s['title'] for s in route['steps']], [
            '閃刀姫－ロゼを召喚', '閃刀姫－シズクを特殊召喚', 'ターンを終了', '閃刀起動－リンケージを発動', '閃刀亜式－レムニスゲートを発動'])
        self.assertEqual(route['steps'][1]['details'], ['選択：閃刀姫－ロゼ（メインモンスターゾーン1）', '場所：EXモンスターゾーン左'])
        self.assertEqual([(e['code'], e['label']) for e in route['steps'][2]['effects']], [(SHIZUKU, '②')])
        self.assertEqual(sorted(i for s in route['steps'] for i in s['responses']), list(range(21)))
        self.assertEqual([r['response'] for r in route['responses']], self.share['route'])
        self.assertEqual(route['final_board']['self']['field'], [{'code': ZERO, 'zone': 5, 'position': 1}])
        self.assertEqual((route['final_board']['self']['deck_count'], route['initial_board']['self']['deck_count']), (38, 39))

    def test_goal(self):
        board = M.describe_trace(self.share['route'], TRACE, self.cards)['final_board']
        self.assertTrue(M.goal_reached(self.share, board, self.cards))
        for change, want in (({'zones': [5]}, True), ({'zones': [6]}, False), ({'goal': {**self.share['goal'], 'removed': [ROZE]}}, False),
                             ({'goal': {**self.share['goal'], 'grave': [LEMNIS, LEMNIS]}}, False)):
            self.assertEqual(M.goal_reached({**self.share, **change}, board, self.cards), want, change)

    def test_stops_at_problem(self):
        def broken(i, **change):
            steps = list(TRACE['steps'])
            steps[i] = {**steps[i], **change}
            return {**TRACE, 'steps': steps}

        route = self.share['route']
        for responses, trace, at, message in (
                (route, broken(4, accepted=False), 4, '受け付け'), (route, broken(4, prompt=None), 4, '求めていない'),
                (route, broken(4, prompt='6300'), 4, '未知の問い合わせ'), (route, {**TRACE, 'steps': TRACE['steps'][:3]}, 3, '届いて'),
                ([*route[:2], 99, *route[3:]], TRACE, 2, '未知の応答')):
            got = M.describe_trace(responses, trace, self.cards)
            self.assertEqual((got['status'], len(got['responses'])), ('failed', at))
            self.assertRegex(got['error'], f'応答 {at}.*{message}')

    def test_engine_input(self):
        got = M.engine_input(self.share, self.cards)
        self.assertEqual((len(got['deck']), got['hand'], len(got['extra']), got['route']), (39, [ROZE], 15, self.share['route']))
        unsupported = M.Cards(None, [(*row[:4], 0) for row in LEDGER])
        self.assertEqual(set(M.engine_input(self.share, unsupported)['deck']), {0})
        with self.assertRaises(M.RouteError):
            M.engine_input({**self.share, 'hand': [123]}, self.cards)


class EngineTest(unittest.TestCase):
    def test_fetch_and_cache(self):
        version = '20261229-e1b38a13'
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            root = Path(d) / 'cache'
            with self.assertRaises(M.RouteError):
                M.ensure_engine(version, root, offline=True)
            with self.assertRaises(M.RouteError):
                M.ensure_engine(version, root, get=mock.Mock(side_effect=[b'x', OSError('切断')]))
            self.assertEqual(list(root.iterdir()), [])
            get = mock.Mock(side_effect=lambda url: url.encode())
            folder = M.ensure_engine(version, root, get=get)
            self.assertEqual((folder / 'defs.bin').read_bytes(), f'{M.ENGINE_URL}/{version}/defs.bin'.encode())
            M.ensure_engine(version, root, offline=True, get=get)
            self.assertEqual(get.call_count, len(M.ENGINE_FILES))

    def test_version_cannot_escape(self):
        get = mock.Mock()
        for version in ('../../etc', '20261229-e1b38a13/..', '20261229-e1b38a13\n', '', '20261229'):
            with self.assertRaises(M.RouteError):
                M.ensure_engine(version, Path('/nonexistent'), get=get)
        get.assert_not_called()

    def test_node_is_restricted(self):
        done = mock.Mock(returncode=0, stdout='{}')
        with mock.patch.object(M.shutil, 'which', return_value='/bin/node'), mock.patch.object(M.subprocess, 'run', return_value=done) as call:
            M.run_engine(Path('/tmp'), {})
        self.assertIn('--permission', call.call_args.args[0])
        self.assertFalse([a for a in call.call_args.args[0] if 'write' in a or 'child' in a])
        with mock.patch.object(M.shutil, 'which', return_value=None), self.assertRaisesRegex(M.RouteError, 'Node'):
            M.run_engine(Path('/tmp'), {})


class CliTest(unittest.TestCase):
    def replayed(self, *argv, trace=TRACE):
        with mock.patch.object(M, 'ensure_engine', return_value=Path('/x')), mock.patch.object(M, 'load_ledger', return_value=LEDGER), \
                mock.patch.object(M, 'run_engine', return_value=trace):
            return run(*argv)

    def test_text(self):
        code, out, err = self.replayed(SAMPLE)
        self.assertEqual((code, err), (0, ''))
        for text in ('メインデッキ 40枚', 'EXデッキ 15枚', '4. 閃刀起動－リンケージを発動  ← 手札', '目標盤面に到達', '適用された効果：閃刀姫－シズクの②'):
            self.assertIn(text, out)

    def test_json(self):
        code, out, _ = self.replayed('--json', SAMPLE)
        got = json.loads(out)
        self.assertEqual((code, got['schema'], got['route']['status'], got['route']['goal_reached']), (0, M.SCHEMA, 'complete', True))
        self.assertEqual(got['route']['raw'], M.decode_share(SAMPLE)['route'])
        first = got['route']['responses'][0]
        self.assertEqual((first['prompt'], first['action']['type'], first['action']['card']['name']), ('idle', 'summon', '閃刀姫－ロゼ'))

    def test_json_zones(self):
        _, out, err = run('--json', encode(share(goal=[[ZERO], [], [], [], [6]])))
        got = json.loads(out)
        self.assertEqual((got['goal']['field'][0]['zone_name'], got['route']), ('EXモンスターゾーン右', {'raw': None, 'status': 'none'}))
        self.assertIn('カード名が分からない', err)

    def test_ydk(self):
        code, out, _ = run('--ydk', encode(share(route=[1])))
        self.assertEqual((code, out), (0, f'#created by board_sim_decode\n#main\n{ROZE}\n{LINKAGE}\n#extra\n{ZERO}\n!side\n'))

    def test_failures_are_loud(self):
        code, out, err = run(encode(share(version=9)))
        self.assertEqual((code, out), (2, ''))
        self.assertIn('未知のフォーマットバージョン', err)
        code, out, err = self.replayed(SAMPLE, trace={**TRACE, 'steps': TRACE['steps'][:3]})
        self.assertEqual(code, 3)
        self.assertTrue('復元できませんでした' in err and '★' in out)
        code, out, err = run('--json', encode(share(engine='v2', route=[0])))
        self.assertEqual((code, json.loads(out)['route']['status']), (3, 'unresolved'))
        self.assertIn('エンジンの版', err)
        code, out, _ = run('--no-replay', SAMPLE)
        self.assertEqual(code, 0)
        self.assertIn('意味は復元していません', out)


if __name__ == '__main__':
    unittest.main()
