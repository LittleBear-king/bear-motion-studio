export function timeline({fps, scenes}) {
  if (!Number.isInteger(fps) || fps <= 0 || !Array.isArray(scenes) || !scenes.length) throw Error('Invalid manifest');
  let from = 0;
  return scenes.map(({id, seconds}) => {
    const frames = seconds * fps;
    if (!['technical','head'].includes(id) || !Number.isInteger(frames) || frames <= 0) throw Error('Invalid scene');
    const result = {id, from, frames};
    from += frames;
    return result;
  });
}
