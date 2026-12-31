interface Turn {
  visitor: AbortSignal;
  start(): Promise<void>;
  refuse(reason: unknown): void;
}

/** Runs work one at a time, because the model has one CPU. The latest request goes first, and
 * beyond `limit` waiting ones the oldest is turned away: a reader who moves a slider leaves
 * old requests behind, and it is not always known that nobody waits for them any more. */
export function createQueue(limit: number) {
  let waiting: Turn[] = [];
  let running = false;

  async function work() {
    if (running) return;
    running = true;
    for (let turn = waiting.pop(); turn; turn = waiting.pop()) {
      if (turn.visitor.aborted) turn.refuse(turn.visitor.reason);
      else await turn.start();
    }
    running = false;
  }

  return <T>(visitor: AbortSignal, job: () => Promise<T>) =>
    new Promise<T>((resolve, refuse) => {
      for (const turn of waiting) if (turn.visitor.aborted) turn.refuse(turn.visitor.reason);
      waiting = waiting.filter((turn) => !turn.visitor.aborted);
      waiting.push({ visitor, refuse, start: () => job().then(resolve, refuse) });
      void work();
      if (waiting.length > limit) waiting.shift()!.refuse(new Error("The model is busy"));
    });
}
