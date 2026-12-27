/* Public action bookkeeping; independent of turn ownership and AI inference. */
(function(root){
  function applyPublicAction(cards, counts, card, action){
    const destinations={hand_grave:'grave',hand_summon:'mzone',hand_activate:'szone'};
    const zone=destinations[action];
    if(!zone||!card.code)throw Error('使用する公開カードを選択してください。');
    const key=card.owner==='opponent'?'opp_hand_count':null;
    if(!key)throw Error('この操作は相手の公開した行動を記録するためのものです。');
    if(!Number.isInteger(counts[key])||counts[key]<1)throw Error('相手の手札枚数が0枚です。現在の枚数を確認してください。');
    let slot;
    if(zone!=='grave'){
      slot=Array.from({length:zone==='mzone'?7:8},(_,i)=>i).find(i=>!cards.some(c=>c.owner===card.owner&&c.zone===zone&&c.slot===i));
      if(slot===undefined)throw Error('そのゾーンに空きがありません。');
    }
    return {cards:[...cards,{owner:card.owner,code:card.code,name:card.name,zone,position:1,...(slot===undefined?{}:{slot})}],counts:{...counts,[key]:counts[key]-1}};
  }
  root.LiveActions={applyPublicAction};
  if(typeof module!=='undefined')module.exports=root.LiveActions;
})(globalThis);
