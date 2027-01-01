"""Tests for scripts/board_sim_decode.py（盤面シミュレーターの共有 URL の復元）。標準ライブラリだけで動き、通信・Node.js・cards.cdb は使わない。"""
import base64
import contextlib
import email.message
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
import urllib.request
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
# 公開サンプル 6 件の d=（閃刀姫は SAMPLE）
SAMPLES = {
    'ドラゴンテイル': (
        'm8G40cjAyMzQyMhSN9Uwydgi0dB4wR0GjXMMYncDkYmC7t8QgsUyoxBKVJSbnGNatv_XORaRfa_PsaSlmZ5j9s6IgBCsG0t6IQTTHrln55hYpiw4x3BPeT0S'
        'wdTMbopEsJ4x2oRMzOn8CyEYU6dqnWNa8qb5HOOJn23nGGIf_zrH-GHpvXOMZ59VQgime5mxEIJFW_j7OYagh6vOsRx_mDjvHBOz2jEIwXLg5_RzrFbPOiAE'
        '08J55edYTFyOnGMw4ZI9x1ijf_ccs0DRh3MswaVu51gmXnt1jmWNw91zLIb7YyZBPAty9ZQpSKbBLZsIDqYJE-4wKDJMZmBhYPw_iZHpP-skRsZJjAxABBRj'
        'ZQSxmIFoMgMHA1AKyGOfxMgKVs4A5DCCxKE0I0ieHQA'
    ),
    '三幻魔': (
        'TY87SANBEIZn9m5JBDuxEbERQQTBuxAxoI2kEcQXNqYyQjobEUSxFALRJt4ZsJAg2AlBYimiIFioMIKdEMQmxMd1ggoaz9nbFAu7H_P6_2H2seoOucOO66YG'
        'c85SYiTrJA5r0E_w1HuigSuzdROZxj1hrjRAuGzfkZhJ95DYiiVNBKMuib_rPgNWPntlYvtrTkPalbSJg0KT5EX3ogHoSO0YENOVggEr-MxoyIV8zIBoOo0y'
        'weTHOMHq8zHB-topwc3GL8Hr_IsGHr2_EV523RLSzzmJznqOxHewSXbyoZ1keaJK8nHqbDc6Yq_UEkWHR1eptWpPsViswZj0UHgI0oc46NBD6QtAboAPNiBX'
        'VZNATyF_wUWe0zUd8uNinBWIepQ9OBMKVuTGz1ZOHFtRiqxoi3ZI3beUIFTmHEgMY-E_'
    ),
    '閃刀姫': SAMPLE,
    '光と闇の儀式': (
        'm8G40cjAyMzQyMhSN9Uwydgi0dB4wR0GjXNMZ76sO8c6p_MvlLi4x_0c63nNDCSCMXWq1jmGHInEcwz3lNcjEYz5ExPOsbpXTD7H-vCsDRLBsFvr6zmm-Vkn'
        'z7EYeXeeYz38iweJYIx3rjjHGMJ85Bzj2WeVEIKp7KsgMsGwMfccY6mDHhLBMveJwzmm9E_eSARj5bI-MDHvHJOj4KpzrFbPOs4xdyXtOseyxuHuOSah0Fnn'
        'mP5rvz7HuF_q1Dkm60kt5xh8DBYDic9O55g2xIqeY1z8-tU5hpOVf84xFD9YNRHs_imTII4HGTwJ4kuQgyZMuMMgxjqJkWEyAwfDfyCDGchmBOJJjIwgYRag'
        'OJgBVsLCwAiSYwcA'
    ),
    'エルフェンノーツ': (
        'm8G40cjAyMzQyMhSN9Uwydgi0dB4wR0GjXMMc5YthxJ7rjKeYzhfE4lM3FNej0Qwpk7VOsfUzG6KRDAnFJxCJnpVNM6x6FZkIhPJGy2QCFb5ZzznWOd0_oUS'
        'F6YXIBHMNwReQYlXVvbnGGZ6KCERjPkLKs6xnjHahEQwd30PmneOIcrh1TnGmDV95xj3S506x3jjSOE5xp9fDc4xtdYkn2NarrzvHDNn445zzB8-Pj3HEpj5'
        '7RzLvi2m51j5dMPOsdp4LjrH2vPr4kSwt6dMhigFy4FsnAj224QJdxgcGRlZJzEyMExmYGH4f46BkYERyJvMBBZgZWT4D5RkBMkxMpxjYEKVZPw_iZEFqB1I'
        'AQU4GEDmQFQzgaTARsJlGUEmAaWZwKL_Wf8jGcUANOo_-38A'
    ),
    'ヤミー': (
        'XZA9SwNBEIZ39m5JKkE7LZNCCQTMhYhaWQgRO4UoVppA_oGIhYWgForKkTMQJeAXmEpESaUSBRsVGdBODQqKlY1NtJBwzu6e5rB5d3bmmXdmtwCHVqfVFbOs'
        'nmg2lol3p2PxrSrrQLP188InrG9o2S-lVEkLPM9fIpyHXlHYThCNeu0N-VSt2Sfm3ug3iuS0g-wkUkNxe5pE9hQ-8Mv6QMgnxtLXsBZxYx2hKC7WtUA2H0E-'
        'F0j4RJj7_cgmFoo-4SI9rmQTDfe-GeGldwzFKtjIK1cCzUo5gWxw5wNFU3QE4W43jXz2sYxGoX0FeUtqA4338APCNk4inLVd0zKZ45z3FbThWl63y7T21Tz9'
        'g23bVTbDHGYyyIE8BZ0gdMzApUgWfu_gcG7kgAPdQFaIcFiQeQBXsKusOJMQWXg3zxAZMGnvKgdV_DN3ZV4BFFGF_6P1ikHJkLtuo2yjjYrKUk7m3mR6EgEB'
        '18tJrjGUFnZpN06hIQFTAsqbXmmoXtlgSuPADw'
    ),
}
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
        for text in ('', 'https://yazirusis.com/yugioh_board_sim/index.html', 'https://x/?q=1', 'd=', 'd=a&d=b', '!!!', f'https://example.test/?{SAMPLE}', f'http://example.test/?{SAMPLE}==',
                     f'?{SAMPLE}', f'https://example.test/{SAMPLE}', f'https://example.test/?x=1#d={SAMPLE}', 'あ', 'AAAAA',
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
        for bad in (65536, 2, 8, 9, -1, [1, 0]):  # 8（手札のシャッフル）は、この問い合わせでは選べない
            with self.assertRaises(M.RouteError, msg=bad):
                self.ask(raw, bad)
        flags = M.parse_prompt(raw)
        self.assertEqual([flags[k] for k in ('can_battle_phase', 'can_end_turn', 'can_shuffle_hand')], [True, True, False])
        with self.assertRaisesRegex(M.RouteError, '途中で切れて'):
            M.parse_prompt(raw[:-1])

    def test_battle(self):
        raw = (b'\x0a\0' + b'\x01' + card(5, 8, 5, u32(81)) + b'\x02' + card(6, 4, 0, b'\0') + card(7, 4, 5, b'\x01') + b'\x01\0')
        prompt = M.parse_prompt(raw)
        effect = {'code': 5, 'controller': 0, 'location': 'szone', 'sequence': 5, 'description': 81}
        attackers = [{'code': 6, 'controller': 0, 'location': 'mzone', 'sequence': 0, 'direct_attack': False},
                     {'code': 7, 'controller': 0, 'location': 'mzone', 'sequence': 5, 'direct_attack': True}]
        self.assertEqual(prompt, {'kind': 'battle', 'message': 10, 'player': 0, 'can_main_phase_2': True, 'can_end_turn': False, 'actions': [
            {'command': 'activate', 'card': effect, 'response': 0}, {'command': 'attack', 'card': attackers[0], 'response': 1},
            {'command': 'attack', 'card': attackers[1], 'response': 65537}]})
        for response, want in ((0, {'type': 'activate', 'card': effect}), (65537, {'type': 'attack', 'card': attackers[1]}),
                               (2, {'type': 'to_main_phase_2'})):
            self.assertEqual(M.interpret(prompt, response), want)
        for bad in (3, 65536, 131073, 4, -1, [1, 0]):  # 3（ターン終了）は、この問い合わせでは選べない
            with self.assertRaises(M.RouteError, msg=bad):
                M.interpret(prompt, bad)
        cards = M.Cards(None, [(7, 0, 33, '攻撃役', 1)])
        self.assertEqual(M.head_title(M.interpret(prompt, 65537), prompt, {}, cards), '攻撃役で攻撃')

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
        for bad in ([0, 4], [0, 2, 0], [0, 4, 7], [0, 8, 6], [0, 8, 7], [2, 4, 0], [0, 4, 0, 0, 4, 1], 3):
            with self.assertRaises(M.RouteError, msg=bad):
                self.ask(raw, bad)

    def test_place_mask(self):
        # 選べるのは、問い合わせを受けた側（プレイヤー 1）のモンスター 2 と、相手側（プレイヤー 0）のフィールドだけ
        mask = 0xffffffff & ~(1 << 2) & ~(1 << (16 + 13))
        for message in (18, 24):
            prompt = M.parse_prompt(bytes([message, 1, 1]) + u32(mask))
            self.assertEqual(prompt['unavailable_mask'], mask)
            self.assertEqual(prompt['places'], [{'controller': 1, 'location': 'mzone', 'sequence': 2, 'zone': 2},
                                                {'controller': 0, 'location': 'szone', 'sequence': 5, 'zone': 12}])
            self.assertEqual(M.interpret(prompt, [0, 8, 5])['places'], prompt['places'][1:])
            with self.assertRaisesRegex(M.RouteError, '選べない'):
                M.interpret(prompt, [0, 4, 2])
        with self.assertRaises(M.RouteError):
            M.parse_prompt(b'\x12\0\x01')

    def test_unsupported_columns(self):
        for location, sequence in ((8, 6), (8, 7), (4, 7)):
            with self.assertRaisesRegex(M.RouteError, '未対応の列'):
                M.parse_prompt(b'\x0c\0' + card(9, location, sequence, b'\0') + u32(221))

    def test_small_prompts(self):
        for raw, response, want in (
                (b'\x13\0' + u32(9) + b'\x05', 4, {'type': 'select_position', 'code': 9, 'position': 4}),
                (b'\x0d\0' + u32(30), 0, {'type': 'no', 'description': 30}),
                (b'\x0e\0\x02' + u32(16, 17), 1, {'type': 'select_option', 'index': 1, 'value': 17}),
                (b'\x8f\0\x02' + u32(3, 4), 0, {'type': 'announce_number', 'index': 0, 'value': 3}),
                (b'\x8e\0', 89631139, {'type': 'announce_card', 'value': 89631139}),
                (b'\x8c\0\x01' + u32(255), 2, {'type': 'announce_race', 'value': 2}),
                (b'\x19\0\0', -1, {'type': 'sort_default'}), (b'\x0a\0\0\0\0\x01', 3, {'type': 'end_turn'})):
            self.assertEqual(self.ask(raw, response), want)
        self.assertEqual(self.ask(b'\x0c\0' + card(9, 4, 0, b'\0') + u32(221), 1)['card']['code'], 9)
        self.assertEqual(self.ask(b'\x19\0\x02' + card(1, 1, 0) + card(2, 1, 1), [1, 0])['order'], [1, 0])
        self.assertEqual(self.ask(b'\x16\0' + struct.pack('<HH', 1, 2) + b'\x01' + card(1, 4, 0, b'\x03\0'), [2, 0])['counts'], [2])
        for raw, response in ((b'\x13\0' + u32(9) + b'\x05', 3), (b'\x0d\0' + u32(30), 2), (b'\x0e\0\x01' + u32(1), 1), (b'\x0a\0\0\0\x01\x01', 0)):
            with self.assertRaises(M.RouteError):
                self.ask(raw, response)

    def test_unknown(self):
        for raw in (b'\x63\0', b'\x0d\x02' + u32(30), b'\x0c\0\x01', b'\x0b\0\x01' + card(1, 3, 0) + b'\0' * 5):
            with self.assertRaises(M.RouteError):
                M.parse_prompt(raw)


class EncodeTest(unittest.TestCase):
    """decode_share() の逆（encode_share・share_url）。"""

    def make(self, **over):
        goal = {**dict.fromkeys(M.GROUPS, []), **over.pop('goal', {'field': [ZERO], 'grave': [LINKAGE]})}
        return {'main': [ROZE, LINKAGE, ROZE, *range(1000, 1037)], 'extra': [ZERO, SHIZUKU], 'hand': [LINKAGE, ROZE, ROZE], 'goal': goal, **over}

    def rejects(self, message, canonical=lambda c: c, **over):
        with self.assertRaisesRegex(M.ShareError, message):
            M.encode_share(self.make(**over), canonical)

    def test_public_samples(self):
        def raw(data):
            return zlib.decompress(base64.urlsafe_b64decode(data + '=' * (-len(data) % 4)), -15)

        self.assertEqual(len(SAMPLES), 6)
        for name, data in SAMPLES.items():
            with self.subTest(name):
                want = M.decode_share(data)
                self.assertTrue(want['route'])
                got = M.encode_share(want)
                self.assertEqual(M.decode_share(got), want)
                self.assertEqual(raw(got), raw(data))  # 圧縮する前の中身は、サイトが書いたものと 1 バイトも違わない
                question = {**want, 'route': None}
                self.assertEqual(M.decode_share(M.share_url(question)), question)

    def test_without_route(self):
        want = self.make()
        got = M.decode_share(M.encode_share(want))
        self.assertEqual(got, {**want, 'engine_version': M.LATEST_ENGINE, 'memo': '', 'zones': None, 'route': None})  # 並び順と重複もそのまま
        self.assertIn(M.LATEST_ENGINE, M.ENGINE_SHA256)
        self.assertEqual(M.LATEST_ENGINE, max(M.ENGINE_SHA256))
        self.assertTrue(M.share_url(want).startswith('https://yazirusis.com/yugioh_board_sim/index.html?d='))

    def test_zones(self):
        goal = {'field': [ZERO, LINKAGE], 'hand': [ROZE]}
        for zones in (None, [5, 7], [0, 12]):
            self.assertEqual(M.decode_share(M.encode_share(self.make(goal=goal, zones=zones)))['zones'], zones)
        for bad in ([5], [5, 13], [5, 5], [], '57'):
            with self.assertRaises(M.ShareError, msg=bad):
                M.encode_share(self.make(goal=goal, zones=bad))

    def test_route(self):
        for route in ([0], [65537, -1, [1, 0], [0, 4, 200]]):
            self.assertEqual(M.decode_share(M.encode_share(self.make(route=route)))['route'], route)
        for bad in ([True], ['1'], [[256]], 'x'):
            with self.assertRaises(M.ShareError, msg=bad):
                M.encode_share(self.make(route=bad))

    def test_deck_size(self):
        for n in (1, 39, 41, 43, 60):  # 40 枚でなくてもよい
            main = [ROZE, *range(1000, 999 + n)]
            share_ = self.make(main=main, hand=[ROZE], goal={'field': [ZERO]})
            self.assertEqual(M.decode_share(M.encode_share(share_))['main'], main)
        self.rejects('1〜60 枚', main=[ROZE, LINKAGE, ROZE, *range(1000, 1058)])
        self.rejects('1〜60 枚', main=[])
        M.encode_share(self.make(extra=[ZERO, *range(2000, 2014)]))
        self.rejects('15 枚を超え', extra=[ZERO, *range(2000, 2015)])

    def test_copies(self):
        self.rejects('同名カードが 3 枚を超え', main=[ROZE] * 4 + [LINKAGE])
        self.rejects('初手に.*枚数を超える', hand=[LINKAGE, LINKAGE])
        self.rejects('初手に.*枚数を超える', hand=[ZERO])  # EX のカードは初手に来ない
        self.rejects('目標盤面に.*枚数を超える', goal={'field': [ZERO], 'grave': [ZERO]})
        self.rejects('目標盤面に.*枚数を超える', goal={'field': [LEMNIS]})
        art = {ROZE + 1: ROZE}
        same = lambda c: art.get(c, c)  # noqa: E731 - イラスト違いは同じカードとして数える
        M.encode_share(self.make(goal={'field': [ROZE + 1]}), same)
        self.rejects('枚数を超える', goal={'field': [ROZE + 1]})
        self.rejects('3 枚を超え', same, main=[ROZE, ROZE, ROZE + 1, ROZE + 1, LINKAGE])

    def test_rejects(self):
        self.rejects('目標盤面が空', goal={})
        self.rejects('初手が空', hand=[])
        for over in ({'hand': [0]}, {'main': [0]}, {'goal': {'field': [0]}}, {'extra': [True]}, {'main': ['1']}, {'main': [1 << 32]}, {'hand': None}):
            self.rejects('カード番号の配列ではありません', **over)
        for bad in ('latest', '../20261231-9312ea5b', 5, None):
            self.rejects('版の書き方', engine_version=bad)
        self.rejects('項目が違います', zone=[5])
        with self.assertRaisesRegex(M.ShareError, '項目が違います'):
            M.encode_share({k: v for k, v in self.make().items() if k != 'hand'})
        with self.assertRaisesRegex(M.ShareError, '目標盤面の項目'):
            M.encode_share({**self.make(), 'goal': {'field': [ZERO]}})
        for memo in ('\ud800', 1.5, None):
            with self.assertRaises(M.ShareError):
                M.encode_share(self.make(memo=memo))

    def test_bad_types_are_share_errors(self):
        loop, pair, deep, goal = [], [], [], dict.fromkeys(M.GROUPS, [])
        loop.append(loop)
        pair.append([0, pair])
        for _ in range(5000):
            deep = [deep]
        goal['field'] = loop
        mixed = {**self.make(), 1: 'x'}
        for bad in (None, [], 'abc', 1, [('main', [1])], mixed, {1: 2, None: 3}):
            with self.assertRaises(M.ShareError, msg=type(bad)):
                M.encode_share(bad)
            with self.assertRaises(M.ShareError):
                M.share_url(bad)
        for key in ('main', 'extra', 'hand', 'goal', 'zones', 'route', 'engine_version', 'memo'):
            for bad in (loop, pair, deep, [deep], {}, {1: 2, 'a': 3}, 1.5, b'x', True, object()):
                with self.subTest(key, bad=type(bad)), self.assertRaises(M.ShareError):
                    M.encode_share({**self.make(), key: bad})
        for bad in (goal, {**dict.fromkeys(M.GROUPS, []), 1: []}, {**dict.fromkeys(M.GROUPS, []), 'grave': None}):
            with self.assertRaises(M.ShareError):
                M.encode_share({**self.make(), 'goal': bad})
        for bad in ([None], [1.5], [{}], [[[1]]], [[-1]], [1 << 31], [1, loop]):
            with self.assertRaisesRegex(M.ShareError, '手順の'):
                M.encode_share(self.make(route=bad))

    def test_msgpack(self):
        """長さや値の境目でも、読む側と合う。"""
        for v in (0, 127, 128, 255, 256, 65535, 65536, (1 << 32) - 1, 1 << 32, -1, -32, -33, -128, -129, -32768, -32769,
                  '', 'a' * 31, 'a' * 32, 'あ' * 90, 'a' * 65536, [1] * 15, [1] * 16, [[None, 'x']] * 70):
            self.assertEqual(M.unpack_msgpack(M.pack_msgpack(v)), v)
        for bad in (True, 1.5, {}, b'x', 1 << 64):
            with self.assertRaises(M.ShareError, msg=bad):
                M.pack_msgpack(bad)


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

        def column(sequence):
            raw = u32(16, 3, LEMNIS, 8 << 8 | sequence << 16 | 1 << 24).hex()
            return broken(4, board=[{**side, 'szone': raw} for side in TRACE['steps'][4]['board']])

        route = self.share['route']
        for responses, trace, at, message in (
                (route, broken(4, accepted=False), 4, '受け付け'), (route, broken(4, prompt=None), 4, '求めていない'),
                (route, broken(4, prompt='6300'), 4, '未知の問い合わせ'),
                (route, column(6), 4, '未対応の列'), (route, column(7), 4, '未対応の列'), (route, {**TRACE, 'steps': TRACE['steps'][:3]}, 3, '届いて'),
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


VERSION = '20261229-e1b38a13'
CONTENT = {name: name.encode() for name in M.ENGINE_FILES}
DIGESTS = {VERSION: {name: hashlib.sha256(data).hexdigest() for name, data in CONTENT.items()}}


def fetch(url):
    return CONTENT[url.rsplit('/', 1)[1]]


class EngineTest(unittest.TestCase):
    def setUp(self):
        for context in (tempfile.TemporaryDirectory(), contextlib.redirect_stderr(io.StringIO()), mock.patch.dict(M.ENGINE_SHA256, DIGESTS)):
            value = context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)
            if isinstance(value, str):
                self.root = Path(value) / 'cache'

    def test_fetch_and_cache(self):
        with self.assertRaises(M.RouteError):
            M.ensure_engine(VERSION, self.root, offline=True)
        for broken in ([b'search_engine.mjs', OSError('切断')], [b'search_engine.mjs', ValueError('不正な値')]):
            with self.assertRaises(M.RouteError):
                M.ensure_engine(VERSION, self.root, get=mock.Mock(side_effect=broken))
            self.assertEqual(list(self.root.iterdir()), [])
        get = mock.Mock(side_effect=fetch)
        folder = M.ensure_engine(VERSION, self.root, get=get)
        self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, CONTENT)
        self.assertEqual([p.name for p in self.root.iterdir()], [VERSION])
        M.ensure_engine(VERSION, self.root, offline=True, get=get)
        self.assertEqual([c.args[0] for c in get.call_args_list], [f'https://yazirusis.com/sim/{VERSION}/{f}' for f in M.ENGINE_FILES])

    def test_digest_checked_on_fetch(self):
        for bad in M.ENGINE_FILES:
            with self.assertRaisesRegex(M.RouteError, f'{re.escape(bad)} の SHA-256'):
                M.ensure_engine(VERSION, self.root, get=lambda url: b'evil' if url.endswith(bad) else fetch(url), allow_unverified=True)
            self.assertEqual(list(self.root.iterdir()), [])

    def test_digest_checked_on_cache(self):
        folder = M.ensure_engine(VERSION, self.root, get=fetch)
        get = mock.Mock()
        for name in M.ENGINE_FILES:
            for change, message in ((lambda p: p.write_bytes(b'evil'), 'SHA-256'), (lambda p: p.unlink(), 'ありません')):
                change(folder / name)
                with self.assertRaisesRegex(M.RouteError, message):
                    M.ensure_engine(VERSION, self.root, get=get, allow_unverified=True)
                (folder / name).write_bytes(CONTENT[name])
        get.assert_not_called()

    def test_lost_race_uses_verified_winner(self):
        for winner, error in ((CONTENT, None), ({**CONTENT, 'defs.bin': b'evil'}, 'SHA-256')):
            root = self.root / str(error)

            def get(url):
                (root / VERSION).mkdir(exist_ok=True)
                for name, data in winner.items():
                    (root / VERSION / name).write_bytes(data)
                return fetch(url)

            with self.assertRaisesRegex(M.RouteError, error) if error else contextlib.nullcontext():
                self.assertEqual(M.ensure_engine(VERSION, root, get=get), root / VERSION)

    def test_unregistered_version(self):
        get, other = mock.Mock(side_effect=fetch), '20990101-00000000'
        with self.assertRaisesRegex(M.RouteError, '--allow-unverified-engine'):
            M.ensure_engine(other, self.root, get=get)
        get.assert_not_called()
        M.ensure_engine(other, self.root, get=get, allow_unverified=True)
        with self.assertRaisesRegex(M.RouteError, '--allow-unverified-engine'):  # 前に許可した版でも、毎回許可が要る
            M.ensure_engine(other, self.root, get=get)

    def test_version_cannot_escape(self):
        get = mock.Mock()
        for version in ('../../etc', '20261229-e1b38a13/..', '20261229-e1b38a13\n', '', '20261229', '２０２６１２２９-e1b38a13',
                        '20261229-e1b38a1３', '20261229-E1B38A13'):
            with self.assertRaisesRegex(M.RouteError, '書き方'):
                M.ensure_engine(version, Path('/nonexistent'), get=get, allow_unverified=True)
        get.assert_not_called()

    def test_ledger(self):
        self.root.mkdir()
        good = [1, 0, 33, '名前', 1]
        path = self.root / 'cards.json'
        path.write_text(json.dumps([good]))
        self.assertEqual(M.load_ledger(self.root), [good])
        for bad in ({}, [], 5, None, [5], [good[:4]], [[*good, 1]], [good, ['1', *good[1:]]], [[-1, *good[1:]]], [[True, *good[1:]]],
                    [[1, 1 << 32, 33, 'x', 1]], [[1, 0, 1.5, 'x', 1]], [[1, 0, 33, None, 1]], [[1, 0, 33, '\ud800', 1]], [[1, 0, 33, 'x', 2]],
                    [[1, 0, 33, 'x', True]]):
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(M.RouteError, '台帳', msg=bad):
                M.load_ledger(self.root)
        for raw in (b'', b'[', b'\xff', b'[' * 200000):
            path.write_bytes(raw)
            with self.assertRaisesRegex(M.RouteError, '台帳', msg=raw[:5]):
                M.load_ledger(self.root)


class DownloadTest(unittest.TestCase):
    URL = f'{M.ENGINE_URL}/{VERSION}/defs.bin'

    def get(self, body, length):
        response = mock.MagicMock(headers={} if length is None else {'Content-Length': length})
        response.read.side_effect = lambda n: body[:n]
        response.__enter__.return_value = response
        with mock.patch.object(M.urllib.request, 'build_opener') as opener:
            opener.return_value.open.return_value = response
            data = M.download(self.URL)
        opener.assert_called_once_with(M.SameOriginRedirect)
        return data

    def test_content_length(self):
        self.assertEqual([self.get(b'abc', n) for n in ('3', None)], [b'abc', b'abc'])
        for length in ('x', '', '-3', '+3', '3.0', '３', '3, 3', '9' * 5000, '\u00a03', '\u30003', '3\n'):
            with self.assertRaisesRegex(M.RouteError, 'Content-Length', msg=length[:9]):
                self.get(b'abc', length)
        for length in ('4', '2', '0'):
            with self.assertRaisesRegex(M.RouteError, '途中で切れ'):
                self.get(b'abc', length)
        with mock.patch.object(M, 'MAX_ENGINE_FILE', 2):
            for length in ('3', None):
                with self.assertRaisesRegex(M.RouteError, '大きすぎ'):
                    self.get(b'abc', length)

    def test_origin(self):
        redirect = M.SameOriginRedirect()
        request = urllib.request.Request(self.URL)

        def follow(url):
            return redirect.redirect_request(request, None, 302, 'Found', email.message.Message(), url)

        for url in ('https://yazirusis.com/other', 'https://yazirusis.com:443/other'):
            self.assertEqual(follow(url).full_url, url)
        with mock.patch.object(M.urllib.request, 'build_opener') as opener:
            for url in ('http://yazirusis.com/x', 'https://example.test/x', 'https://yazirusis.com.example.test/x', 'https://yazirusis.com@example.test/x',
                        'https://user@yazirusis.com/x', 'https://yazirusis.com:8443/x', 'https://www.yazirusis.com/x', 'file:///etc/passwd',
                        'ftp://yazirusis.com/x', 'https://[broken/x', ''):
                for call in (follow, M.download):
                    with self.assertRaisesRegex(M.RouteError, '取得先', msg=url):
                        call(url)
        opener.assert_not_called()


class ReplayTest(unittest.TestCase):
    def call(self, *, sandbox=('box', '--'), result=None, route=(), allow=False, node='/bin/node'):
        result = result or (0, json.dumps({**TRACE, 'steps': []}).encode(), b'')
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            for name in M.ENGINE_FILES:
                (folder / name).write_bytes(b'x')
            with mock.patch.object(M.shutil, 'which', return_value=node), mock.patch.object(M, 'find_sandbox', return_value=sandbox), \
                    mock.patch.object(M, 'run_limited', return_value=result) as limited, contextlib.redirect_stderr(io.StringIO()) as err:
                try:
                    M.run_engine(folder, {'route': list(route)}, allow, version='unregistered')
                finally:
                    self.limited, self.err = limited, err.getvalue()
        return limited.call_args.args[0]

    def test_node_is_restricted(self):
        command = self.call()
        self.assertEqual(command[:2], ['box', '--'])
        self.assertIn('--permission', command)
        self.assertFalse([a for a in command if 'write' in a or 'child' in a])
        with self.assertRaisesRegex(M.RouteError, 'Node'):
            self.call(node=None)

    def test_fails_closed_without_isolation(self):
        with self.assertRaisesRegex(M.RouteError, '--allow-unisolated-replay'):
            self.call(sandbox=None)
        self.limited.assert_not_called()
        self.assertIn('--permission', self.call(sandbox=None, allow=True))
        self.assertIn('隔離せずに', self.err)
        self.assertEqual(self.call(allow=True)[0], 'box')  # 隔離できるなら、許可があっても隔離する

    def test_sandbox_must_really_isolate(self):
        def find(*outputs, tools=('bwrap',)):
            results = [o if isinstance(o, Exception) else mock.Mock(returncode=o[0], stdout=o[1]) for o in outputs]
            with mock.patch.object(M.shutil, 'which', side_effect=lambda t: f'/bin/{t}' if t in tools else None), \
                    mock.patch.object(M.os, 'readlink', return_value='net:[1]'), mock.patch.object(M.subprocess, 'run', side_effect=results):
                got = M.find_sandbox('/bin/node', Path('/x'))
            return got and got[0]

        self.assertEqual(find((0, 'net:[2]')), '/bin/bwrap')
        for failed in ((0, 'net:[1]'), (1, 'net:[2]'), (0, ''), (0, 'x'), OSError('x'), subprocess.TimeoutExpired('x', 1)):
            self.assertIsNone(find(failed), failed)
        self.assertIsNone(find(tools=()))
        with mock.patch.object(M.os, 'readlink', side_effect=OSError):
            self.assertIsNone(M.find_sandbox('/bin/node', Path('/x')))
        commands = M.sandbox_commands('/bin/node', Path('/x'))
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0][0], 'bwrap')
        self.assertIn('--unshare-all', commands[0])

    def test_response_limit(self):
        self.call(route=[0] * M.MAX_RESPONSES)
        with self.assertRaisesRegex(M.RouteError, '多すぎ'):
            self.call(route=[0] * (M.MAX_RESPONSES + 1))
        self.limited.assert_not_called()
        script = M.REPLAY.read_text(encoding='utf-8')
        self.assertIn(f'MAX_RESPONSES = {M.MAX_RESPONSES};', script)
        self.assertIn(f'DUMMY_DECK = {M.DUMMY_DECK};', script)
        self.assertIn('BOARD_SIM_HOST_NET_NS', script)
        self.assertIn('size < 0', script)

    def test_bad_output(self):
        good = TRACE['steps'][0]
        board = good['board']
        self.assertEqual(M.parse_trace(json.dumps(TRACE).encode(), 21), TRACE)
        bad = [b'', b'{', b'\xff', b'[' * 200000, b'null', b'[]', b'{}', b'9' * 5000]
        bad += [json.dumps({**TRACE, **change}).encode() for change in (
            {'initial': None}, {'initial': board[:1]}, {'initial': [{}, {}]}, {'initial': [{**board[0], 'hand': 'xy'}, board[1]]},
            {'initial': [{**board[0], 'hand': 'abc'}, board[1]]}, {'initial': [{**board[0], 'hand': 5}, board[1]]},
            {'steps': None}, {'steps': [5]}, {'steps': [{}]}, {'steps': [good] * 22},
            *({'steps': [{**good, **step}]} for step in (
                {'prompt': 5}, {'prompt': 'zz'}, {'prompt': None}, {'accepted': 1}, {'board': None}, {'accepted': False},
                {'effects': None}, {'effects': [5]}, {'effects': [[1, 2]]}, {'effects': [[1, 2, '3']]}, {'effects': [[1, 2, -1]]})))]
        for data in bad:
            with self.assertRaises(M.RouteError, msg=data[:80]):
                M.parse_trace(data, 21)
        for data in (b'00', b'ff00000000', b'1000000001000000',
                     # 壊れた盤面レコード（フラグ欠落・末尾余剰バイト・未知フラグ）
                     b'0c0000000000000001000000',
                     b'1400000003000000010000000200000099999999',
                     b'10000000030000800100000002000000'):
            with self.assertRaises(M.RouteError, msg=data):
                M.parse_query(bytes.fromhex(data.decode()))
        # MSG 10 で controller=2 のカードは拒否
        bad_battle = bytes([10, 0, 1]) + (1000).to_bytes(4, 'little') + bytes([2, 4, 0]) + (0).to_bytes(4, 'little') + bytes([0, 0, 0])
        with self.assertRaisesRegex(M.RouteError, 'コントローラー'):
            M.parse_prompt(bad_battle)
        # MSG 24 で同一ゾーンの重複指定は拒否
        dup_prompt = M.parse_prompt(bytes([24, 0, 2]) + (0).to_bytes(4, 'little'))
        with self.assertRaisesRegex(M.RouteError, '重複'):
            M.interpret(dup_prompt, [0, 4, 0, 0, 4, 0])
        with self.assertRaisesRegex(M.RouteError, '終了コード 9.*だめ'):
            self.call(result=(9, b'', 'だめ'.encode() + b'\xff'))

    def test_output_is_limited(self):
        def python(code, data=b'', **kw):
            return M.run_limited([sys.executable, '-c', code], data, **{'timeout': 30, 'limits': (1000, 100), **kw})

        echo = 'import sys; sys.stdout.write(sys.stdin.read()); sys.stderr.write("e" * 100); sys.exit(4)'
        self.assertEqual(python(echo, b'x' * 1000), (4, b'x' * 1000, b'e' * 100))
        forever = 'import sys\nwhile True: sys.{}.write("x" * 4096)'
        for stream in ('stdout', 'stderr'):
            with self.assertRaisesRegex(M.RouteError, f'{stream}.*上限'):
                python(forever.format(stream))
        for code in ('import time; time.sleep(60)', 'import os, time; os.close(1); os.close(2); time.sleep(60)'):
            start = time.monotonic()
            with self.assertRaises(subprocess.TimeoutExpired):
                python(code, timeout=0.5)
            self.assertLess(time.monotonic() - start, 20)
        with tempfile.TemporaryDirectory() as d:  # 孫プロセスも残さない
            path = Path(d) / 'pid'
            with self.assertRaises(subprocess.TimeoutExpired):
                python(f'import subprocess, sys, time\np = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
                       f'open({str(path)!r}, "w").write(str(p.pid)); time.sleep(60)', timeout=2)
            self.assertTrue(self.gone(int(path.read_text())))

    @staticmethod
    def gone(pid):
        for _ in range(100):
            try:
                if Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] == 'Z':
                    return True
                os.kill(pid, 0)
            except (ProcessLookupError, FileNotFoundError):
                return True
            time.sleep(0.05)
        return False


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
        code, out, err = run('--json', encode(share(engine='20990101-00000000', route=[0])))
        self.assertEqual((code, json.loads(out)['route']['raw']), (3, [0]))
        self.assertIn('--allow-unverified-engine', err)
        code, out, _ = run('--no-replay', SAMPLE)
        self.assertEqual(code, 0)
        self.assertIn('意味は復元していません', out)

    def test_broken_boundaries_keep_partial_result(self):
        """台帳・再生出力・取得のどこが壊れていても、デッキと生の応答列を出して終了コード 3。"""
        def check(argv, message):
            for form in ([], ['--json']):
                code, out, err = run(*form, *argv, SAMPLE)
                self.assertEqual(code, 3, message)
                self.assertRegex(err, message)
                if form:
                    got = json.loads(out)
                    self.assertEqual((len(got['deck']['main']), got['route']['raw'], got['route']['status']),
                                     (40, M.decode_share(SAMPLE)['route'], 'unresolved'))
                else:
                    self.assertTrue('メインデッキ 40枚' in out and '生の応答列' in out)

        ledger = json.dumps(LEDGER).encode()
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / VERSION
            folder.mkdir()
            for name, data in {**CONTENT, 'cards.json': ledger}.items():
                (folder / name).write_bytes(data)
            argv = ['--engine-dir', d, '--offline']
            check(argv, 'SHA-256')
            with mock.patch.object(M, 'verify_engine'), mock.patch.object(M.shutil, 'which', return_value='/bin/node'), \
                    mock.patch.object(M, 'find_sandbox', return_value=['box']):
                for output in (b'{}', b'null', b'[', b'{"initial": 1}'):
                    with mock.patch.object(M, 'run_limited', return_value=(0, output, b'')):
                        check(argv, '再生の出力')
                with mock.patch.object(M, 'run_limited', side_effect=M.RouteError('上限を超えました')):
                    check(argv, '上限')
                (folder / 'cards.json').write_text('[[1]]')
                check(argv, '台帳')
        response = mock.MagicMock(headers={'Content-Length': 'abc'})
        response.__enter__.return_value = response
        with tempfile.TemporaryDirectory() as d, mock.patch.object(M.urllib.request, 'build_opener') as opener:
            opener.return_value.open.return_value = response
            check(['--engine-dir', d], 'Content-Length')

    def test_flags_reach_the_checks(self):
        for argv, want in (([], False), (['--allow-unverified-engine', '--allow-unisolated-replay'], True)):
            with mock.patch.object(M, 'ensure_engine', return_value=Path('/x')) as engine, \
                    mock.patch.object(M, 'load_ledger', return_value=LEDGER), mock.patch.object(M, 'run_engine', return_value=TRACE) as replay:
                self.assertEqual(run(*argv, SAMPLE)[0], 0)
            self.assertEqual((engine.call_args.kwargs['allow_unverified'], replay.call_args.args[2]), (want, want))


if __name__ == '__main__':
    unittest.main()
