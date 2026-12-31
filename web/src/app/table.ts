export type Cell = string | number | null;

export interface Row {
  id: string;
  cells: Cell[];
}

export interface Column {
  label: string;
  /** Text of a number; without it the column holds text. */
  format?: (value: number) => string;
}

export interface Action {
  label: string;
  run(id: string): void;
  /** What the button does, for readers who cannot see its row. */
  describe(row: Row): string;
}

const order = new Intl.Collator("en", { numeric: true, sensitivity: "base" });

/** Sorted copy. Missing values come last in both directions. */
export function sortRows(rows: Row[], column: number, descending: boolean): Row[] {
  const sign = descending ? -1 : 1;
  return [...rows].sort((a, b) => {
    const [x, y] = [a.cells[column]!, b.cells[column]!];
    if (x === null || y === null) return Number(x === null) - Number(y === null);
    return sign * (typeof x === "number" && typeof y === "number" ? x - y : order.compare(String(x), String(y)));
  });
}

/** A table that sorts by a click on a heading; `action` puts a button before each row. */
export function createTable(host: HTMLElement, caption: string, action?: Action) {
  const table = host.appendChild(document.createElement("table"));
  table.createCaption().textContent = caption;
  const head = table.createTHead().insertRow();
  const body = table.createTBody();
  const note = host.appendChild(document.createElement("p"));
  let columns: Column[] = [];
  let rows: Row[] = [];
  let sorted: { column: number; descending: boolean } | null = null;

  body.addEventListener("click", (event) => {
    const button = (event.target as Element).closest("button");
    if (button) action?.run(button.dataset.id!);
  });

  function drawHead() {
    head.replaceChildren();
    if (action) head.appendChild(document.createElement("th")).textContent = action.label;
    columns.forEach(({ label, format }, column) => {
      const cell = head.appendChild(document.createElement("th"));
      cell.scope = "col";
      if (format) cell.className = "number";
      const button = cell.appendChild(document.createElement("button"));
      button.type = "button";
      button.textContent = label;
      button.addEventListener("click", () => {
        sorted = { column, descending: sorted?.column === column && !sorted.descending };
        markSorted();
        drawBody();
        host.scrollTop = 0;
      });
    });
    markSorted();
  }

  function markSorted() {
    [...head.cells].slice(action ? 1 : 0).forEach((cell, column) => {
      if (sorted?.column === column) cell.setAttribute("aria-sort", sorted.descending ? "descending" : "ascending");
      else cell.removeAttribute("aria-sort");
    });
  }

  function drawBody() {
    const list = sorted ? sortRows(rows, sorted.column, sorted.descending) : rows;
    body.replaceChildren(...list.map((row) => {
      const line = document.createElement("tr");
      if (action) {
        const button = line.insertCell().appendChild(document.createElement("button"));
        button.type = "button";
        button.textContent = action.label;
        button.dataset.id = row.id;
        button.setAttribute("aria-label", action.describe(row));
      }
      row.cells.forEach((value, i) => {
        const cell = line.insertCell();
        const { format } = columns[i]!;
        cell.textContent = value === null ? "–" : format && typeof value === "number" ? format(value) : String(value);
        if (format) cell.className = "number";
      });
      return line;
    }));
  }

  return {
    /** Other columns start unsorted; the same ones keep the reader's choice. */
    show(next: Column[], content: Row[], empty: string) {
      const same = next.length === columns.length && next.every(({ label }, i) => label === columns[i]!.label);
      columns = next;
      rows = content;
      if (!same) {
        sorted = null;
        drawHead();
        host.scrollTop = 0;
      }
      drawBody();
      table.hidden = rows.length === 0;
      note.hidden = rows.length > 0;
      note.textContent = empty;
    },
  };
}
